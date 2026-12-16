"""Typed failures used across the public pa-eval API."""

from __future__ import annotations


class PaEvalError(Exception):
    """Base class for expected, user-facing pa-eval failures."""


class ValidationError(PaEvalError):
    """Input or evidence failed an invariant."""


class EnvironmentUnavailableError(PaEvalError):
    """External sandbox, proxy, or host precondition is unavailable."""


class AgentCrashError(PaEvalError):
    """The agent subprocess or channel crashed, exited prematurely, or errored."""
