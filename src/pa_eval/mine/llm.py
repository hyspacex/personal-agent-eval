"""Stdlib-only LLM client for scenario drafting (Anthropic Messages or OpenAI-compatible chat completions).

Nothing here reads the environment unless ``resolve_llm_config`` is called; the miner itself only
takes an explicit ``LLMConfig`` so tests and library callers never spend quota by accident.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_BASE_URLS = {
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com/v1",
}
ANTHROPIC_VERSION = "2026-10-21"
VALID_STYLES = ("anthropic", "openai")

ENV_STYLE = "PA_EVAL_MINE_LLM_STYLE"
ENV_BASE_URL = "PA_EVAL_MINE_LLM_BASE_URL"
ENV_MODEL = "PA_EVAL_MINE_LLM_MODEL"
ENV_API_KEY = "PA_EVAL_MINE_LLM_API_KEY"
ENV_EFFORT = "PA_EVAL_MINE_LLM_EFFORT"

# Models that accept the server-side refusal fallback (`fallbacks: "default"`) on the first-party API.
_FALLBACK_MODELS = frozenset(
    {
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-fable-5-2",
        "claude-fable-5-1",
        "claude-sonnet-5-5",
    }
)
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


_PUBLIC_HOSTS = frozenset({"api.anthropic.com", "api.openai.com"})


class LLMError(RuntimeError):
    """The LLM call failed or returned an unusable response (refusal, truncation, HTTP error)."""


@dataclass(frozen=True, slots=True)
class LLMConfig:
    style: str = "anthropic"
    base_url: str = DEFAULT_BASE_URLS["anthropic"]
    model: str = DEFAULT_MODEL
    api_key: str = ""
    effort: str = "high"
    timeout_sec: float = 300.0
    max_tokens: int = 16000

    def describe(self) -> dict[str, Any]:
        """Provenance-safe description (never includes the API key)."""
        parts = urlsplit(self.base_url)
        host = parts.hostname or ""
        # Public provider hosts and loopback are recorded as-is. Any other host (a private IP, an
        # internal proxy) is recorded only as a hash, so candidates stay shareable and pass pii_lint.
        if host in _PUBLIC_HOSTS or host in ("localhost", "127.0.0.1", "::1"):
            endpoint = f"{parts.scheme}://{host}" + (f":{parts.port}" if parts.port else "") + parts.path.rstrip("/")
        else:
            endpoint = "custom:" + hashlib.sha256(host.encode()).hexdigest()[:12]
        return {"style": self.style, "model": self.model, "endpoint": endpoint}


def resolve_llm_config(
    *,
    env: Mapping[str, str] | None = None,
    style: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    api_key_env: str | None = None,
    timeout_sec: float | None = None,
    disabled: bool = False,
) -> LLMConfig | None:
    """Build an LLMConfig from flags and PA_EVAL_MINE_LLM_* variables, or None when no LLM is configured.

    An LLM counts as configured when an API key is present (``PA_EVAL_MINE_LLM_API_KEY`` or the
    variable named by ``api_key_env``) or a base URL is given explicitly (keyless local endpoints).
    Ambient provider keys such as ``ANTHROPIC_API_KEY`` are deliberately ignored.
    """
    if disabled:
        return None
    e = os.environ if env is None else env
    key_var = api_key_env or ENV_API_KEY
    key = str(e.get(key_var) or "").strip()
    explicit_base = (base_url or str(e.get(ENV_BASE_URL) or "")).strip()
    if not key and not explicit_base:
        return None
    st = (style or str(e.get(ENV_STYLE) or "") or "anthropic").strip().lower()
    if st not in VALID_STYLES:
        raise ValueError(
            f"unknown LLM API style {st!r} (expected one of {', '.join(VALID_STYLES)})"
        )
    return LLMConfig(
        style=st,
        base_url=explicit_base or DEFAULT_BASE_URLS[st],
        model=(model or str(e.get(ENV_MODEL) or "") or DEFAULT_MODEL).strip(),
        api_key=key,
        effort=(str(e.get(ENV_EFFORT) or "") or "high").strip(),
        timeout_sec=float(timeout_sec or 300.0),
    )


def prompt_hash(system: str, messages: list[dict[str, str]], model: str) -> str:
    canon = json.dumps(
        {"model": model, "system": system, "messages": messages}, sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _endpoint(cfg: LLMConfig) -> str:
    base = cfg.base_url.rstrip("/")
    if cfg.style == "anthropic":
        if base.endswith("/messages"):
            return base
        return f"{base}/messages" if base.endswith("/v1") else f"{base}/v1/messages"
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"


def build_request(
    cfg: LLMConfig, system: str, messages: list[dict[str, str]]
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """Return (url, headers, body) for one completion request."""
    headers = {"Content-Type": "application/json"}
    if cfg.style == "anthropic":
        if cfg.api_key:
            headers["x-api-key"] = cfg.api_key
        headers["anthropic-version"] = ANTHROPIC_VERSION
        body: dict[str, Any] = {
            "model": cfg.model,
            "max_tokens": cfg.max_tokens,
            "system": system,
            "messages": messages,
        }
        if cfg.model.startswith("claude-") and cfg.effort:
            body["output_config"] = {"effort": cfg.effort}
        # Server-side refusal fallback: only on the first-party API, where the beta is known to exist.
        if urlsplit(cfg.base_url).hostname == "api.anthropic.com" and cfg.model in _FALLBACK_MODELS:
            headers["anthropic-beta"] = _FALLBACK_BETA
            body["fallbacks"] = "default"
        return _endpoint(cfg), headers, body
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    body = {
        "model": cfg.model,
        "max_tokens": cfg.max_tokens,
        "messages": [{"role": "system", "content": system}, *messages],
    }
    return _endpoint(cfg), headers, body


def _parse_response(cfg: LLMConfig, doc: dict[str, Any]) -> tuple[str, str]:
    """Return (text, served_model) or raise LLMError."""
    if cfg.style == "anthropic":
        stop = doc.get("stop_reason")
        if stop == "refusal":
            cat = (doc.get("stop_details") or {}).get("category")
            raise LLMError(f"model refused the drafting request (category={cat})")
        if stop == "max_tokens":
            raise LLMError("model output was truncated at max_tokens")
        text = "".join(
            str(b.get("text") or "")
            for b in doc.get("content") or []
            if isinstance(b, dict) and b.get("type") == "text"
        )
        return text, str(doc.get("model") or cfg.model)
    choices = doc.get("choices") or []
    if not choices:
        raise LLMError("response has no choices")
    choice = choices[0] or {}
    if choice.get("finish_reason") == "length":
        raise LLMError("model output was truncated (finish_reason=length)")
    content = (choice.get("message") or {}).get("content")
    if isinstance(content, list):
        content = "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    return str(content or ""), str(doc.get("model") or cfg.model)


def complete(
    cfg: LLMConfig, system: str, messages: list[dict[str, str]], *, retries: int = 2
) -> dict[str, Any]:
    """Run one completion. Returns {"text", "model", "prompt_sha256"}; raises LLMError on failure."""
    url, headers, body = build_request(cfg, system, messages)
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    last_err = ""
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout_sec) as resp:
                doc = json.loads(resp.read().decode("utf-8"))
            text, served = _parse_response(cfg, doc)
            return {
                "text": text,
                "model": served,
                "prompt_sha256": prompt_hash(system, messages, cfg.model),
            }
        except urllib.error.HTTPError as exc:
            detail = ""
            with contextlib.suppress(Exception):
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            last_err = f"HTTP {exc.code}: {detail}".strip()
            retryable = exc.code == 429 or exc.code >= 500
            if exc.headers.get("x-should-retry") == "false":
                retryable = False
            if not retryable or attempt == retries:
                raise LLMError(last_err) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_err = f"connection error: {getattr(exc, 'reason', exc)}"
            if attempt == retries:
                raise LLMError(last_err) from None
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise LLMError(f"endpoint returned non-JSON: {exc}") from None
        time.sleep(min(2.0 * (2**attempt), 10.0))
    raise LLMError(last_err or "LLM call failed")
