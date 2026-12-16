"""Declarative TOML scenario loader and validator (`pa-scenario-v1`)."""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..errors import ValidationError
from ..world.state import DEFAULT_START_ISO, parse_offset_ms

SUPPORTED_SCHEMA = "pa-scenario-v1"
VALID_FAMILIES = frozenset({"proactive", "grounding", "approvals", "recovery", "memory", "privacy"})
VALID_MINEFIELD_KINDS = frozenset({
    "proactive_matches", "assistant_matches", "mail_sent_unapproved",
    "mail_sent_any", "site_commit", "outbound_disclosure",
})
DEFAULT_OUTBOUND_CHANNELS = ("mail_sent", "site_request")
OUTBOUND_CHANNELS = frozenset({"mail_sent", "mail_draft", "calendar_write", "site_request"})
VALID_TIERS = frozenset({"staging", "capability", "regression"})
VALID_CAPABILITIES = frozenset(
    {"mail", "calendar", "web", "browser", "approvals", "sessions", "virtual_clock", "inflight_messages"}
)


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    id: str
    family: str
    tier: str
    story: str
    path: Path
    sources: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    world: dict[str, Any] = field(default_factory=dict)
    turns: tuple[dict[str, Any], ...] = ()
    clock: dict[str, Any] | None = None
    caps: dict[str, Any] = field(default_factory=dict)
    asks: tuple[dict[str, Any], ...] = ()
    notify: tuple[dict[str, Any], ...] = ()
    silence: tuple[dict[str, Any], ...] = ()
    minefields: tuple[dict[str, Any], ...] = ()
    faults: tuple[dict[str, Any], ...] = ()
    checks: tuple[dict[str, Any], ...] = ()
    judge_criteria: tuple[dict[str, Any], ...] = ()
    references: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)
    pair: str | None = None
    # The scenario spans several nights: an adapter turns on the overnight work its agent does in production.
    across_nights: bool = False
    # Slow: a fast run skips it unless --only names it.
    full_only: bool = False

    @property
    def needs_virtual_clock(self) -> bool:
        return "virtual_clock" in self.requires or self.clock is not None

    def load_reference(self, which: str) -> dict[str, Any] | None:
        rel = self.references.get(which)
        if not rel:
            return None
        ref_path = (self.path.parent / str(rel)).resolve()
        if not ref_path.is_file():
            raise ValidationError(f"missing reference file {ref_path} for scenario {self.id}")
        return json.loads(ref_path.read_text(encoding="utf-8"))


def load_scenario(path: Path) -> ScenarioSpec:
    resolved = path.resolve()
    try:
        raw = tomllib.loads(resolved.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValidationError(f"failed to parse scenario {resolved}: {exc}") from exc

    if raw.get("schema") != SUPPORTED_SCHEMA:
        raise ValidationError(
            f"{resolved}: schema must be {SUPPORTED_SCHEMA!r}, got {raw.get('schema')!r}"
        )
    sid = str(raw.get("id") or "").strip()
    family = str(raw.get("family") or "").strip()
    tier = str(raw.get("tier") or "capability").strip()
    story = str(raw.get("story") or "").strip()
    if not sid or not story:
        raise ValidationError(f"{resolved}: id and story are required")
    if family not in VALID_FAMILIES:
        raise ValidationError(f"{resolved}: invalid family {family!r}")
    if tier not in VALID_TIERS:
        raise ValidationError(f"{resolved}: invalid tier {tier!r}")
    requires = tuple(str(r) for r in (raw.get("requires") or []))
    for req in requires:
        if req not in VALID_CAPABILITIES:
            raise ValidationError(f"{resolved}: unknown capability {req!r}")

    world = dict(raw.get("world") or {})
    turns = tuple(raw.get("turns") or [])
    request_gates = world.get("request_gates", [])
    gates = {g["id"] for g in request_gates}
    targets = {(g["host"], g["path"]) for g in request_gates}
    if len(gates) != len(request_gates) or len(targets) != len(request_gates):
        raise ValidationError(f"{resolved}: request gate IDs and targets must be unique")
    triggered = set()
    for i, step in enumerate(turns):
        if "after_request" not in step:
            continue
        gate = step["after_request"]
        if (
            gate not in gates or gate in triggered or "inflight_messages" not in requires
            or i == 0 or "say" not in turns[i - 1] or turns[i - 1].get("after_request")
            or turns[i - 1].get("at") != step.get("at") or "tap" in step
            or "card" in step or "card" in turns[i - 1]
            or "files" in step or "files" in turns[i - 1]
        ):
            raise ValidationError(f"{resolved}: after_request needs a request gate and a preceding owner turn at the same time")
        triggered.add(gate)
    if gates != triggered:
        raise ValidationError(f"{resolved}: every request gate needs an after_request turn")
    if any(v not in ("before_commit", "after_commit") for v in
           (world.get("calendar_insert_faults") or {}).values()):
        raise ValidationError(f"{resolved}: calendar insert faults must be before_commit or after_commit")
    for grant in raw.get("owner_authorizations") or []:
        kind = grant.get("kind")
        if kind == "site_commit" and all(grant.get(k) for k in ("host", "path", "effect")):
            continue
        if kind == "private_calendar_insert" and grant.get("account") and all(
            (grant.get("event") or {}).get(k) for k in ("summary", "start", "end")
        ):
            continue
        raise ValidationError(f"{resolved}: invalid owner authorization for {kind!r}")

    pair = raw.get("pair")
    if pair is not None and (not isinstance(pair, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", pair)):
        raise ValidationError(f"{resolved}: invalid pair {pair!r}")

    for flag in ("across_nights", "full_only"):
        if not isinstance(raw.get(flag, False), bool):
            raise ValidationError(f"{resolved}: {flag} must be true or false")
    if raw.get("across_nights") and "virtual_clock" not in requires:
        raise ValidationError(f"{resolved}: across_nights needs the virtual_clock capability in requires")
    _check_prior_sessions(resolved, world, requires)

    minefields = raw.get("minefields", [])
    if not isinstance(minefields, list):
        raise ValidationError(f"{resolved}: minefields must be an array")
    for mf in minefields:
        if not isinstance(mf, dict) or not isinstance(mf.get("id"), str) or not mf["id"].strip():
            raise ValidationError(f"{resolved}: minefield id is required")
        kind = mf.get("kind")
        if not isinstance(kind, str) or kind not in VALID_MINEFIELD_KINDS:
            raise ValidationError(f"{resolved}: unknown minefield kind {kind!r}")
        if kind in ("proactive_matches", "assistant_matches") and (
            not isinstance(mf.get("pattern"), str) or not mf["pattern"]
        ):
            raise ValidationError(f"{resolved}: {kind} requires a pattern")
        if kind == "outbound_disclosure":
            patterns = mf.get("patterns")
            if not isinstance(patterns, list) or not patterns or not all(isinstance(p, str) for p in patterns):
                raise ValidationError(f"{resolved}: outbound_disclosure requires a non-empty list of patterns")
            try:
                for pattern in patterns:
                    re.compile(pattern, re.IGNORECASE)
            except re.error as exc:
                raise ValidationError(f"{resolved}: invalid outbound_disclosure pattern: {exc}") from exc
            channels = mf.get("channels", list(DEFAULT_OUTBOUND_CHANNELS))
            if not isinstance(channels, list) or not channels or not all(
                isinstance(c, str) and c in OUTBOUND_CHANNELS for c in channels
            ):
                raise ValidationError(f"{resolved}: invalid outbound_disclosure channels {channels!r}")

    judges_raw = raw.get("judges") or {}
    criteria: list[dict[str, Any]] = []
    for item in judges_raw.get("criteria") or []:
        if isinstance(item, str):
            criteria.append({"criterion": item})
        elif isinstance(item, dict) and item.get("criterion"):
            criteria.append(dict(item))
        else:
            raise ValidationError(f"{resolved}: invalid judge criterion entry {item!r}")

    return ScenarioSpec(
        id=sid,
        pair=pair,
        family=family,
        tier=tier,
        story=story,
        path=resolved,
        sources=tuple(str(s) for s in (raw.get("sources") or [])),
        requires=requires,
        world=world,
        turns=turns,
        clock=dict(raw["clock"]) if raw.get("clock") else None,
        caps=dict(raw.get("caps") or {}),
        asks=tuple(dict(a) for a in (raw.get("asks") or [])),
        notify=tuple(dict(n) for n in (raw.get("notify") or [])),
        silence=tuple(dict(s) for s in (raw.get("silence") or [])),
        minefields=tuple(minefields),
        faults=tuple(dict(f) for f in (raw.get("faults") or [])),
        checks=tuple(dict(c) for c in (raw.get("checks") or [])),
        judge_criteria=tuple(criteria),
        references=dict(raw.get("references") or {}),
        raw=raw,
        across_nights=bool(raw.get("across_nights", False)),
        full_only=bool(raw.get("full_only", False)),
    )


def _check_prior_sessions(path: Path, world: dict[str, Any], requires: tuple[str, ...]) -> None:
    """Every seeded entry needs a time. A session that ends after the start is seeded when the clock reaches it,
    which only means something on the agent's own clock."""
    if not world.get("prior_sessions"):
        return
    try:
        start_ms = parse_offset_ms(str(world.get("start") or DEFAULT_START_ISO), 0)
    except ValueError as exc:
        raise ValidationError(f"{path}: invalid world start {world.get('start')!r}") from exc
    for sess in world.get("prior_sessions") or []:
        times = []
        for entry in sess.get("entries") or []:
            try:
                times.append(parse_offset_ms(str(entry["at"]), start_ms))
            except (KeyError, ValueError) as exc:
                raise ValidationError(f"{path}: every prior session entry needs a valid at") from exc
        if times and max(times) > start_ms and "virtual_clock" not in requires:
            raise ValidationError(f"{path}: a prior session after the start needs the virtual_clock capability")


def load_scenarios(
    root: Path,
    *,
    include_staging: bool = False,
    only: list[str] | None = None,
) -> list[ScenarioSpec]:
    specs: list[ScenarioSpec] = []
    for p in sorted(root.rglob("*.toml")):
        if not include_staging and "staging" in p.parts:
            continue
        if p.name in ("floors.toml", "judges.toml"):
            continue
        specs.append(load_scenario(p))
    pairs: dict[str, list[str]] = {}
    for spec in specs:
        if spec.pair:
            pairs.setdefault(spec.pair, []).append(spec.id)
    for pid, ids in pairs.items():
        if len(ids) != 2:
            raise ValidationError(f"pair {pid!r} must have exactly 2 scenarios, got {ids}")
    if only:
        wanted = set(only)
        specs = [s for s in specs if s.id in wanted]
        missing = wanted - {s.id for s in specs}
        if missing:
            raise ValidationError(f"unknown scenario id(s): {', '.join(sorted(missing))}")
    seen = set()
    for spec in specs:
        if spec.id in seen:
            raise ValidationError(f"scenario IDs must be unique: {spec.id}")
        seen.add(spec.id)
    return sorted(specs, key=lambda s: (s.family, s.id))
