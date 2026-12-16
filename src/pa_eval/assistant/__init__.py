"""Personal-assistant evaluation engine (scenarios, channels, checks, judges, scoring, reporting)."""

from __future__ import annotations

from .runner import run_assistant_suite, verify_references
from .schema import ScenarioSpec, load_scenario, load_scenarios

__all__ = [
    "ScenarioSpec",
    "load_scenario",
    "load_scenarios",
    "run_assistant_suite",
    "verify_references",
]
