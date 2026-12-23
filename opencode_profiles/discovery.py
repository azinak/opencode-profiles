"""Provider/model discovery, streaming health probes, and ``opencode reload``.

HTTP is handled with ``httpx`` (declared as a runtime dependency in
``pyproject.toml``). That keeps streaming, timeouts, and SSE parsing simple,
makes every code path unit-testable with ``httpx.MockTransport`` (no network),
and is thread-friendly because ``httpx.Client`` may be shared across threads.

Public API
----------
* :func:`normalize_base_url`, :func:`candidate_model_urls`
* :func:`discover_models` -> :class:`ModelDiscoveryResult` (resolved baseURL,
  sorted/deduplicated model IDs, per-endpoint attempts)
* :func:`probe_chat_completions`, :func:`probe_responses`, :func:`probe_model`,
  :func:`probe_profile` -> :class:`ProbeResult` / :class:`ModelProbeReport`
* :func:`run_opencode_reload` -> :class:`ReloadResult`

Secrets: API keys are only placed in request headers. Error messages and log
records never contain the full key; when a key is referenced it is shown as
``prefix...last4`` (see :func:`mask_secret`).
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit, urlunsplit

import httpx

from .models import (
    PACKAGE_OPENAI_COMPATIBLE,
    PACKAGE_OPENAI_RESPONSES,
    ProbeResult,
    Profile,
)

__all__ = [
    "DEFAULT_TIMEOUT",
    "PROBE_PROMPT",
    "MODEL_ENDPOINT_SUFFIXES",
    "PROTOCOL_CHAT_COMPLETIONS",
    "PROTOCOL_RESPONSES",
    "PROTOCOL_PACKAGES",
    "PACKAGE_PROTOCOLS",
    "CHAT_COMPLETIONS_PATH",
    "RESPONSES_PATH",
    "PROBE_STATUSES",
    "STATUS_OK",
    "STATUS_EMPTY_STREAM",
    "STATUS_401_UNAUTHORIZED_CLIENT",
    "STATUS_402_PAYMENT_REQUIRED",
    "STATUS_503_NO_CHANNEL",
    "STATUS_TIMEOUT",
    "STATUS_ERROR",
    "DiscoveryError",
    "InvalidBaseURLError",
    "ModelDiscoveryError",
    "DiscoveryAttempt",
    "ModelDiscoveryResult",
    "ModelProbeReport",
    "ReloadResult",
    "mask_secret",
    "redact_text",
    "normalize_base_url",
    "candidate_model_urls",
    "build_headers",
    "discover_models",
    "probe_chat_completions",
    "probe_responses",
    "probe_model",
    "probe_profile",
    "run_opencode_reload",
]

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 15.0
PROBE_PROMPT = "Reply OK"
RELOAD_TIMEOUT = 30.0
RELOAD_EXECUTABLE = "opencode"

# Model-list candidates, tried in this order. Suffixes that would duplicate a
# version segment already present in the user's base URL are skipped.
MODEL_ENDPOINT_SUFFIXES: tuple[str, ...] = ("/models", "/v1/models", "/api/v1/models")

PROTOCOL_CHAT_COMPLETIONS = "chat_completions"
PROTOCOL_RESPONSES = "responses"
CHAT_COMPLETIONS_PATH = "/chat/completions"
RESPONSES_PATH = "/responses"
PROTOCOL_PACKAGES: dict[str, str] = {
    PROTOCOL_CHAT_COMPLETIONS: PACKAGE_OPENAI_COMPATIBLE,
    PROTOCOL_RESPONSES: PACKAGE_OPENAI_RESPONSES,
}
PACKAGE_PROTOCOLS: dict[str, str] = {pkg: proto for proto, pkg in PROTOCOL_PACKAGES.items()}

STATUS_OK = "ok"
STATUS_EMPTY_STREAM = "empty_stream"
STATUS_401_UNAUTHORIZED_CLIENT = "401_unauthorized_client"
STATUS_402_PAYMENT_REQUIRED = "402_payment_required"
STATUS_503_NO_CHANNEL = "503_no_channel"
STATUS_TIMEOUT = "timeout"
STATUS_ERROR = "error"
PROBE_STATUSES: tuple[str, ...] = (
    STATUS_OK,
    STATUS_EMPTY_STREAM,
    STATUS_401_UNAUTHORIZED_CLIENT,
    STATUS_402_PAYMENT_REQUIRED,
    STATUS_503_NO_CHANNEL,
    STATUS_TIMEOUT,
    STATUS_ERROR,
)
_HTTP_STATUS_TO_PROBE: dict[int, str] = {
    401: STATUS_401_UNAUTHORIZED_CLIENT,
    402: STATUS_402_PAYMENT_REQUIRED,
    503: STATUS_503_NO_CHANNEL,
}
_ERROR_SNIPPET_LIMIT = 300


# ---------------------------------------------------------------------------
# Errors and result types
# ---------------------------------------------------------------------------


class DiscoveryError(Exception):
    """Base class for discovery/probe failures."""


class InvalidBaseURLError(DiscoveryError, ValueError):
    """The supplied base URL is not a usable http(s) URL."""


class ModelDiscoveryError(DiscoveryError):
    """No candidate model endpoint could be used."""

    def __init__(
        self,
        message: str,
        *,
        attempts: Iterable["DiscoveryAttempt"] = (),
        status_code: int | None = None,
    ):
        super().__init__(message)
        self.attempts = list(attempts)
        self.status_code = status_code


@dataclass(frozen=True)
class DiscoveryAttempt:
    """One model-endpoint attempt made by :func:`discover_models`."""

    url: str
    outcome: str  # ok | http_error | not_found | timeout | invalid_json | invalid_shape | request_error
    status_code: int | None = None
    detail: str = ""


@dataclass(frozen=True)
class ModelDiscoveryResult:
    """Outcome of a successful model discovery.

    ``base_url`` is the resolved API base (the endpoint that answered minus
    ``/models``), suitable for ``settings.baseURL`` and for the health probes.
    """

    base_url: str
    models_url: str
    models: list[str]
    status_code: int = 200
    attempts: list[DiscoveryAttempt] = field(default_factory=list)


@dataclass(frozen=True)
class ModelProbeReport:
    """Health of one model across both wire protocols, with a recommendation.

    ``results`` maps protocol name (``chat_completions`` / ``responses``) to
    its :class:`ProbeResult`. ``recommended_package`` is the provider package
    for the fastest protocol that returned a token, or ``None`` if neither
    protocol worked.
    """

    provider_id: str
    model_id: str
    results: dict[str, ProbeResult]

    @property
    def recommended(self) -> ProbeResult | None:
        working = [r for r in self.results.values() if r.status == STATUS_OK]
        if not working:
            return None

        def rank(result: ProbeResult) -> tuple[float, int]:
            ttft = result.ttft_ms if result.ttft_ms is not None else float("inf")
            # On a tie prefer chat/completions, the most widely supported protocol.
            return (ttft, 0 if result.protocol == PROTOCOL_CHAT_COMPLETIONS else 1)

        return min(working, key=rank)

    @property
    def recommended_package(self) -> str | None:
        best = self.recommended
        return best.package if best is not None else None

    @property
    def ok(self) -> bool:
        return self.recommended is not None

    @property
    def chat_completions(self) -> ProbeResult | None:
        return self.results.get(PROTOCOL_CHAT_COMPLETIONS)

    @property
    def responses(self) -> ProbeResult | None:
        return self.results.get(PROTOCOL_RESPONSES)


@dataclass(frozen=True)
class ReloadResult:
    """Result of running ``opencode reload`` without a shell."""

    command: tuple[str, ...]
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out and self.error is None


# ---------------------------------------------------------------------------
# Secret masking and headers
# ---------------------------------------------------------------------------


def mask_secret(secret: str | None) -> str:
    """Return ``prefix...last4`` for a long secret, or ``***`` for short/empty ones."""
    if not secret:
        return "***"
    if len(secret) < 12:
        return "***"
    return f"{secret[:4]}...{secret[-4:]}"


def redact_text(text: str, secret: str | None) -> str:
    """Replace every occurrence of ``secret`` in ``text`` with its masked form."""
    if secret and len(secret) >= 4:
        text = text.replace(secret, mask_secret(secret))
    return text


def build_headers(
    api_key: str | None,
    custom_headers: Mapping[str, str] | None = None,
    *,
    accept: str = "application/json",
) -> dict[str, str]:
    """Build request headers: ``Accept``, ``Authorization: Bearer``, then custom.

    Custom headers are applied last and may override ``Authorization`` (for
    gateways that use another auth header or scheme).
    """
    headers: dict[str, str] = {"Accept": accept}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if custom_headers:
        custom = {str(name): str(value) for name, value in custom_headers.items()}
        if any(name.lower() == "authorization" for name in custom):
            headers.pop("Authorization", None)
        headers.update(custom)
    return headers


# ---------------------------------------------------------------------------
# Base URL handling and model discovery
# ---------------------------------------------------------------------------


def normalize_base_url(url: str) -> str:
    """Validate and normalize a user-supplied base URL.

    Strips whitespace and trailing slashes, lower-cases the scheme, and rejects
    non-http(s) URLs, whitespace, and query strings/fragments. The path (for
    example ``/api/v1``) is preserved.
    """
    if not isinstance(url, str):
        raise InvalidBaseURLError("base URL must be a string")
    raw = url.strip()
    if not raw:
        raise InvalidBaseURLError("base URL must not be empty")
    if any(ch.isspace() for ch in raw):
        raise InvalidBaseURLError(f"base URL must not contain whitespace: {url!r}")
    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise InvalidBaseURLError(
            f"base URL must start with http:// or https://; got {url!r}"
        )
    if not parts.netloc:
        raise InvalidBaseURLError(f"base URL must include a host; got {url!r}")
    if parts.query or parts.fragment:
        raise InvalidBaseURLError(
            f"base URL must not include a query string or fragment; got {url!r}"
        )
    return urlunsplit((scheme, parts.netloc, parts.path.rstrip("/"), "", ""))


def candidate_model_urls(base_url: str) -> list[str]:
    """Return model-list endpoints to try, in order, without duplicating ``/v1``.

    ``https://api.river.ai`` -> ``/models``, ``/v1/models``, ``/api/v1/models``;
    ``https://api.river.ai/v1`` -> only ``https://api.river.ai/v1/models``;
    ``https://top-tools-ai.com/api/v1`` -> only ``.../api/v1/models``.
    """
    base = normalize_base_url(base_url)
    path = urlsplit(base).path.rstrip("/")
    suffixes = [MODEL_ENDPOINT_SUFFIXES[0]]
    if not path.endswith(("/v1", "/api/v1")):
        suffixes.append(MODEL_ENDPOINT_SUFFIXES[1])
        if not path.endswith("/api"):
            suffixes.append(MODEL_ENDPOINT_SUFFIXES[2])
    return [base + suffix for suffix in suffixes]


def _ms(seconds: float) -> float:
    return round(max(seconds, 0.0) * 1000.0, 2)


def _now() -> float:
    """Monotonic clock in seconds (module-level so tests can inject a fake clock)."""
    return time.perf_counter()


def _status_line(status_code: int) -> str:
    try:
        reason = httpx.codes.get_reason_phrase(status_code)
    except Exception:  # pragma: no cover - defensive for exotic status codes
        reason = ""
    return f"HTTP {status_code} {reason}".strip()


def _snippet(text: str, secret: str | None = None, *, limit: int = _ERROR_SNIPPET_LIMIT) -> str:
    compact = " ".join((text or "").split())
    compact = redact_text(compact, secret)
    if len(compact) > limit:
        compact = compact[: limit - 1].rstrip() + "…"
    return compact


def _validate_timeout(timeout: float) -> float:
    try:
        value = float(timeout)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"timeout must be a positive number; got {timeout!r}") from exc
    if value <= 0:
        raise ValueError(f"timeout must be a positive number; got {timeout!r}")
    return value


def _extract_model_ids(payload: Any) -> list[str]:
    """Parse OpenAI-style ``{"data": [...]}``, ``{"models": [...]}``, or a plain list."""
    shape_error = "expected a JSON object with a 'data' list or a plain list of models"
    if isinstance(payload, dict):
        raw = payload.get("data")
        if not isinstance(raw, list):
            raw = payload.get("models")
        if not isinstance(raw, list):
            raise ValueError(shape_error)
    elif isinstance(payload, list):
        raw = payload
    else:
        raise ValueError(shape_error)

    ids: set[str] = set()
    for item in raw:
        model_id: Any = None
        if isinstance(item, str):
            model_id = item
        elif isinstance(item, dict):
            model_id = item.get("id")
        if isinstance(model_id, str) and model_id.strip():
            ids.add(model_id.strip())
    if raw and not ids:
        raise ValueError("model list contained no usable model IDs")
    return sorted(ids)


def _http_failure_message(status: int, detail: str = "", api_key: str | None = None) -> str:
    line = _status_line(status)
    text = {
        401: f"authentication failed ({line})",
        402: f"payment required ({line})",
        403: f"access forbidden ({line})",
        503: f"service unavailable / no channel ({line})",
    }.get(status, f"request failed ({line})")
    if api_key and status in (401, 402, 403):
        text += f" for API key {mask_secret(api_key)}"
    if detail:
        text += f": {detail}"
    return text


def _attempt_summary(attempt: DiscoveryAttempt) -> str:
    labels = {
        "ok": "ok",
        "not_found": "not found",
        "invalid_json": "invalid JSON",
        "invalid_shape": "unexpected JSON shape",
        "timeout": "timed out",
        "request_error": "request failed",
        "http_error": "request failed",
    }
    label = labels.get(attempt.outcome, attempt.outcome)
    if attempt.outcome == "ok":
        return f"ok ({attempt.detail})" if attempt.detail else "ok"
    if attempt.status_code is not None:
        label = f"{label} ({_status_line(attempt.status_code)})"
    return f"{label}: {attempt.detail}" if attempt.detail else label


def discover_models(
    base_url: str,
    api_key: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    client: httpx.Client | None = None,
) -> ModelDiscoveryResult:
    """Find a provider's model-list endpoint and return the resolved base URL.

    Candidates come from :func:`candidate_model_urls` and are tried in order.
    401/402/403 (plus timeouts and transport errors) stop immediately with a
    clear message; 404, other HTTP failures, invalid JSON, and unexpected
    shapes are recorded and the next candidate is tried. Both OpenAI-style
    ``{"data": [{"id": ...}]}`` and plain-list responses are accepted.

    Pass an ``httpx.Client`` (for example one backed by ``httpx.MockTransport``)
    to reuse a connection pool or to test without network access; an injected
    client is not closed.
    """
    timeout = _validate_timeout(timeout)
    if not isinstance(api_key, str):
        raise TypeError("api_key must be a string")
    normalized = normalize_base_url(base_url)
    candidates = candidate_model_urls(normalized)
    request_headers = build_headers(api_key, headers, accept="application/json")
    attempts: list[DiscoveryAttempt] = []

    logger.debug(
        "discovering models at %s with key=%s (%d candidate endpoint(s))",
        normalized,
        mask_secret(api_key),
        len(candidates),
    )

    owns_client = client is None
    http = client if client is not None else httpx.Client()
    try:
        for url in candidates:
            try:
                response = http.get(url, headers=request_headers, timeout=timeout)
            except httpx.TimeoutException:
                detail = f"timed out after {timeout:g}s"
                attempts.append(DiscoveryAttempt(url, "timeout", None, detail))
                raise ModelDiscoveryError(
                    f"{detail} while fetching models from {url}", attempts=attempts
                ) from None
            except httpx.HTTPError as exc:
                detail = redact_text(f"{type(exc).__name__}: {exc}", api_key)
                attempts.append(DiscoveryAttempt(url, "request_error", None, detail))
                raise ModelDiscoveryError(
                    f"could not reach {url}: {detail}", attempts=attempts
                ) from None

            status = response.status_code
            if status in (401, 402, 403):
                detail = _snippet(response.text, api_key)
                attempts.append(DiscoveryAttempt(url, "http_error", status, detail))
                raise ModelDiscoveryError(
                    _http_failure_message(status, detail, api_key),
                    attempts=attempts,
                    status_code=status,
                )

            if 200 <= status < 300:
                try:
                    payload = response.json()
                except ValueError:
                    detail = _snippet(response.text, api_key) or "response body was not JSON"
                    attempts.append(DiscoveryAttempt(url, "invalid_json", status, detail))
                    continue
                try:
                    models = _extract_model_ids(payload)
                except ValueError as exc:
                    attempts.append(DiscoveryAttempt(url, "invalid_shape", status, str(exc)))
                    continue
                resolved = url[: -len("/models")]
                attempts.append(
                    DiscoveryAttempt(url, "ok", status, f"{len(models)} model(s)")
                )
                logger.debug(
                    "model discovery succeeded at %s: %d model(s), key=%s",
                    url,
                    len(models),
                    mask_secret(api_key),
                )
                return ModelDiscoveryResult(
                    base_url=resolved,
                    models_url=url,
                    models=models,
                    status_code=status,
                    attempts=attempts,
                )

            # 404 and other non-auth HTTP failures: record and try the next candidate.
            detail = _snippet(response.text, api_key)
            outcome = "not_found" if status == 404 else "http_error"
            attempts.append(DiscoveryAttempt(url, outcome, status, detail))
    finally:
        if owns_client:
            http.close()

    summary = "; ".join(f"{a.url} -> {_attempt_summary(a)}" for a in attempts)
    if attempts and all(a.outcome == "not_found" for a in attempts):
        message = (
            f"no models endpoint found ({_status_line(404)}): tried "
            + ", ".join(a.url for a in attempts)
        )
    elif attempts and all(a.outcome == "invalid_json" for a in attempts):
        message = f"model endpoint returned invalid JSON for every candidate: {summary}"
    elif attempts and all(a.outcome == "invalid_shape" for a in attempts):
        message = f"model endpoint returned an unexpected JSON shape for every candidate: {summary}"
    else:
        message = f"could not fetch models from any candidate endpoint for {normalized}: {summary}"
    raise ModelDiscoveryError(
        message,
        attempts=attempts,
        status_code=attempts[-1].status_code if attempts else None,
    )


# ---------------------------------------------------------------------------
# Streaming health probe
# ---------------------------------------------------------------------------

_ERROR_KEYWORDS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("no channel", "no_channel", "channel not available"), STATUS_503_NO_CHANNEL),
    (
        ("unauthorized", "invalid api key", "invalid_api_key", "invalid authentication"),
        STATUS_401_UNAUTHORIZED_CLIENT,
    ),
    (
        ("payment required", "payment_required", "insufficient balance", "insufficient quota",
         "insufficient_quota", "insufficient credits", "insufficient_credit"),
        STATUS_402_PAYMENT_REQUIRED,
    ),
)


@dataclass(frozen=True)
class _Consumed:
    status: str
    ttft_ms: float | None = None
    latency_ms: float | None = None
    error: str | None = None


def _classify_error_code(code: Any) -> str | None:
    number: int | None = None
    if isinstance(code, bool):
        return None
    if isinstance(code, int):
        number = code
    elif isinstance(code, str) and code.strip().isdigit():
        number = int(code.strip())
    return _HTTP_STATUS_TO_PROBE.get(number) if number is not None else None


def _stream_error_details(payload: Any, api_key: str | None) -> tuple[str, str] | None:
    """Return ``(probe_status, message)`` if a decoded SSE payload is an error object."""
    if not isinstance(payload, dict):
        return None
    error_obj: Any = None
    if payload.get("type") == "response.failed":
        response_obj = payload.get("response")
        if isinstance(response_obj, dict):
            error_obj = response_obj.get("error")
        if not error_obj:
            error_obj = {"message": "response failed"}
    elif payload.get("type") == "error" or payload.get("object") == "error" or "error" in payload:
        if "error" in payload:
            error_obj = payload.get("error")
            if not error_obj:
                return None  # e.g. {"error": null} on a normal chunk
        else:
            error_obj = payload
    else:
        return None

    err_type: Any = None
    if isinstance(error_obj, dict):
        message = error_obj.get("message") or error_obj.get("detail")
        if not message and isinstance(error_obj.get("error"), (str, dict)):
            message = error_obj["error"]
        if isinstance(message, dict):
            message = message.get("message") or json.dumps(message, ensure_ascii=False)
        if not message:
            message = json.dumps(error_obj, ensure_ascii=False)
        code = error_obj.get("code", error_obj.get("status", error_obj.get("status_code")))
        err_type = error_obj.get("type")
    else:
        message = str(error_obj)
        code = None

    status = _classify_error_code(code)
    if status is None:
        haystack = f"{message} {code or ''} {err_type or ''}".lower()
        for keywords, mapped in _ERROR_KEYWORDS:
            if any(keyword in haystack for keyword in keywords):
                status = mapped
                break
    if status is None:
        status = STATUS_ERROR
    text = _snippet(str(message), api_key, limit=200)
    return status, f"stream error: {text}"


def _chat_has_token(payload: Any) -> bool:
    """True when a chat/completions payload (chunk or full body) carries output text."""
    if not isinstance(payload, dict) or payload.get("error"):
        return False
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        for key in ("delta", "message"):
            part = choice.get(key)
            if not isinstance(part, dict):
                continue
            for field_name in ("content", "reasoning_content", "reasoning"):
                value = part.get(field_name)
                if isinstance(value, str) and value:
                    return True
        text = choice.get("text")
        if isinstance(text, str) and text:
            return True
    return False


def _responses_has_text(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    output_text = obj.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return True
    output = obj.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict):
                    continue
                for key in ("text", "output_text"):
                    value = part.get(key)
                    if isinstance(value, str) and value.strip():
                        return True
    return False


def _responses_has_token(payload: Any) -> bool:
    """True when a Responses API event (or full response object) carries output text."""
    if not isinstance(payload, dict) or payload.get("error"):
        return False
    event_type = payload.get("type")
    if isinstance(event_type, str):
        if event_type.endswith(".delta"):
            delta = payload.get("delta")
            if isinstance(delta, str):
                return bool(delta)
            return isinstance(delta, (dict, list)) and bool(delta)
        if event_type == "response.output_text.done":
            text = payload.get("text")
            return isinstance(text, str) and bool(text)
        if event_type == "response.completed":
            return _responses_has_text(payload.get("response"))
        return False
    return _responses_has_text(payload)


def _timeout_consumed(timeout: float, start: float) -> _Consumed:
    return _Consumed(
        status=STATUS_TIMEOUT,
        latency_ms=_ms(_now() - start),
        error=f"timed out after {timeout:g}s waiting for the first token",
    )


def _consume_body(
    response: httpx.Response,
    *,
    protocol: str,
    start: float,
    timeout: float,
    api_key: str | None,
) -> _Consumed:
    """Read an SSE (or plain JSON) 200 response until the first content token.

    TTFT is the elapsed time when the first non-empty content delta arrives.
    The stream is closed immediately after that, so only a few tokens are used.
    """
    has_token = _chat_has_token if protocol == PROTOCOL_CHAT_COMPLETIONS else _responses_has_token
    parse_error: str | None = None
    raw_lines: list[str] = []

    for line in response.iter_lines():
        stripped = line.strip()
        elapsed = _now() - start
        if elapsed > timeout:
            return _timeout_consumed(timeout, start)
        if not stripped or stripped.startswith((":", "event:", "id:", "retry:")):
            continue
        if not stripped.startswith("data:"):
            # Non-SSE content (for example a server that ignored stream=true).
            raw_lines.append(stripped)
            continue

        data = stripped[len("data:"):].strip()
        if not data:
            continue
        if data == "[DONE]":
            break
        try:
            payload = json.loads(data)
        except ValueError as exc:
            if parse_error is None:
                parse_error = f"invalid JSON in event stream: {exc}"
            continue

        error = _stream_error_details(payload, api_key)
        if error is not None:
            status, message = error
            return _Consumed(status=status, latency_ms=_ms(_now() - start), error=message)
        if has_token(payload):
            elapsed_ms = _ms(elapsed)
            return _Consumed(status=STATUS_OK, ttft_ms=elapsed_ms, latency_ms=elapsed_ms)

    now_elapsed = _now() - start
    if raw_lines:
        joined = "\n".join(raw_lines)
        try:
            payload = json.loads(joined)
        except ValueError:
            snippet = _snippet(joined, api_key, limit=120)
            message = "invalid JSON in response body"
            return _Consumed(
                status=STATUS_ERROR,
                latency_ms=_ms(now_elapsed),
                error=f"{message}: {snippet}" if snippet else message,
            )
        error = _stream_error_details(payload, api_key)
        if error is not None:
            status, message = error
            return _Consumed(status=status, latency_ms=_ms(now_elapsed), error=message)
        if has_token(payload):
            elapsed_ms = _ms(now_elapsed)
            return _Consumed(status=STATUS_OK, ttft_ms=elapsed_ms, latency_ms=elapsed_ms)
        return _Consumed(
            status=STATUS_EMPTY_STREAM,
            latency_ms=_ms(now_elapsed),
            error="response contained no content",
        )
    if parse_error is not None:
        return _Consumed(status=STATUS_ERROR, latency_ms=_ms(now_elapsed), error=parse_error)
    return _Consumed(
        status=STATUS_EMPTY_STREAM,
        latency_ms=_ms(now_elapsed),
        error="stream ended without any content tokens",
    )


def _make_probe_result(
    *,
    provider_id: str,
    model_id: str,
    protocol: str,
    endpoint: str,
    status: str,
    status_code: int | None = None,
    ttft_ms: float | None = None,
    latency_ms: float | None = None,
    error: str | None = None,
) -> ProbeResult:
    return ProbeResult(
        provider_id=provider_id,
        model_id=model_id,
        ok=status == STATUS_OK,
        status_code=status_code,
        latency_ms=latency_ms,
        error=error,
        status=status,
        ttft_ms=ttft_ms,
        package=PROTOCOL_PACKAGES[protocol],
        protocol=protocol,
        endpoint=endpoint,
    )


def _probe_protocol(
    protocol: str,
    base_url: str,
    api_key: str,
    model_id: str,
    *,
    headers: Mapping[str, str] | None,
    timeout: float,
    client: httpx.Client | None,
    provider_id: str,
    prompt: str,
) -> ProbeResult:
    timeout = _validate_timeout(timeout)
    if not isinstance(api_key, str):
        raise TypeError("api_key must be a string")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    base = normalize_base_url(base_url)

    if protocol == PROTOCOL_CHAT_COMPLETIONS:
        path = CHAT_COMPLETIONS_PATH
        body: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
        }
    elif protocol == PROTOCOL_RESPONSES:
        path = RESPONSES_PATH
        body = {"model": model_id, "input": prompt, "stream": True}
    else:
        raise ValueError(f"unknown protocol {protocol!r}")

    endpoint = base + path
    request_headers = build_headers(api_key, headers, accept="text/event-stream")

    def make(**kwargs: Any) -> ProbeResult:
        return _make_probe_result(
            provider_id=provider_id,
            model_id=model_id,
            protocol=protocol,
            endpoint=endpoint,
            **kwargs,
        )

    logger.debug(
        "probing %s endpoint=%s model=%s key=%s",
        protocol,
        endpoint,
        model_id,
        mask_secret(api_key),
    )
    start = _now()
    owns_client = client is None
    http = client if client is not None else httpx.Client()
    try:
        try:
            with http.stream(
                "POST", endpoint, headers=request_headers, json=body, timeout=timeout
            ) as response:
                status_code = response.status_code
                if status_code != 200:
                    detail = ""
                    try:
                        response.read()
                        detail = _snippet(response.text, api_key)
                    except (httpx.HTTPError, httpx.StreamError):
                        detail = ""
                    probe_status = _HTTP_STATUS_TO_PROBE.get(status_code, STATUS_ERROR)
                    logger.debug(
                        "probe %s model=%s -> HTTP %s (%s)",
                        endpoint,
                        model_id,
                        status_code,
                        probe_status,
                    )
                    return make(
                        status=probe_status,
                        status_code=status_code,
                        latency_ms=_ms(_now() - start),
                        error=_http_failure_message(status_code, detail, api_key),
                    )

                consumed = _consume_body(
                    response, protocol=protocol, start=start, timeout=timeout, api_key=api_key
                )
                logger.debug(
                    "probe %s model=%s -> %s (ttft_ms=%s)",
                    endpoint,
                    model_id,
                    consumed.status,
                    consumed.ttft_ms,
                )
                return make(
                    status=consumed.status,
                    status_code=status_code,
                    ttft_ms=consumed.ttft_ms,
                    latency_ms=consumed.latency_ms,
                    error=consumed.error,
                )
        except httpx.TimeoutException:
            logger.debug("probe %s model=%s -> timeout", endpoint, model_id)
            return make(
                status=STATUS_TIMEOUT,
                latency_ms=_ms(_now() - start),
                error=f"timed out after {timeout:g}s",
            )
        except (httpx.HTTPError, httpx.StreamError) as exc:
            detail = redact_text(f"{type(exc).__name__}: {exc}", api_key)
            logger.debug("probe %s model=%s -> transport error: %s", endpoint, model_id, detail)
            return make(
                status=STATUS_ERROR,
                latency_ms=_ms(_now() - start),
                error=f"request failed: {detail}",
            )
    finally:
        if owns_client:
            http.close()


def probe_chat_completions(
    base_url: str,
    api_key: str,
    model_id: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    client: httpx.Client | None = None,
    provider_id: str = "",
    prompt: str = PROBE_PROMPT,
) -> ProbeResult:
    """Probe ``POST <base>/chat/completions`` (``@opencode/ai/providers/openai-compatible``)."""
    return _probe_protocol(
        PROTOCOL_CHAT_COMPLETIONS,
        base_url,
        api_key,
        model_id,
        headers=headers,
        timeout=timeout,
        client=client,
        provider_id=provider_id,
        prompt=prompt,
    )


def probe_responses(
    base_url: str,
    api_key: str,
    model_id: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    client: httpx.Client | None = None,
    provider_id: str = "",
    prompt: str = PROBE_PROMPT,
) -> ProbeResult:
    """Probe ``POST <base>/responses`` (``@opencode/ai/providers/openai/responses``)."""
    return _probe_protocol(
        PROTOCOL_RESPONSES,
        base_url,
        api_key,
        model_id,
        headers=headers,
        timeout=timeout,
        client=client,
        provider_id=provider_id,
        prompt=prompt,
    )


def probe_model(
    base_url: str,
    api_key: str,
    model_id: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    client: httpx.Client | None = None,
    provider_id: str = "",
    prompt: str = PROBE_PROMPT,
    parallel: bool = True,
) -> ModelProbeReport:
    """Probe both protocols for one model and recommend the best working package.

    With ``parallel=True`` (default) the two requests run on worker threads
    sharing one ``httpx.Client`` (thread-safe); results are always ordered
    ``chat_completions`` then ``responses``. An injected client is not closed.
    """
    timeout = _validate_timeout(timeout)
    base = normalize_base_url(base_url)
    if not isinstance(api_key, str):
        raise TypeError("api_key must be a string")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    protocols = (PROTOCOL_CHAT_COMPLETIONS, PROTOCOL_RESPONSES)

    def run(protocol: str, http: httpx.Client | None) -> ProbeResult:
        return _probe_protocol(
            protocol,
            base,
            api_key,
            model_id,
            headers=headers,
            timeout=timeout,
            client=http,
            provider_id=provider_id,
            prompt=prompt,
        )

    results: dict[str, ProbeResult]
    if not parallel:
        results = {protocol: run(protocol, client) for protocol in protocols}
    else:
        owns_client = client is None
        http = client if client is not None else httpx.Client()
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = {protocol: pool.submit(run, protocol, http) for protocol in protocols}
                results = {protocol: futures[protocol].result() for protocol in protocols}
        finally:
            if owns_client:
                http.close()
    return ModelProbeReport(provider_id=provider_id, model_id=model_id, results=results)


def probe_profile(
    profile: Profile,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    client: httpx.Client | None = None,
    max_workers: int | None = None,
    parallel: bool = True,
) -> list[ModelProbeReport]:
    """Probe every model of every provider in ``profile`` (both protocols each).

    Reports are returned in profile order (providers, then models). With
    ``parallel=True`` up to ``max_workers`` models (default 4) are probed
    concurrently.
    """
    _validate_timeout(timeout)
    targets = [
        (provider_id, model_id, provider)
        for provider_id, provider in profile.providers.items()
        for model_id in provider.models
    ]
    if not targets:
        return []

    owns_client = client is None
    http = client if client is not None else httpx.Client()
    try:
        if parallel and len(targets) > 1:
            workers = max_workers if max_workers is not None else min(4, len(targets))
            if workers < 1:
                raise ValueError("max_workers must be at least 1")
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        probe_model,
                        provider.base_url,
                        provider.api_key,
                        model_id,
                        headers=provider.headers,
                        timeout=timeout,
                        client=http,
                        provider_id=provider_id,
                        parallel=True,
                    )
                    for provider_id, model_id, provider in targets
                ]
                return [future.result() for future in futures]
        return [
            probe_model(
                provider.base_url,
                provider.api_key,
                model_id,
                headers=provider.headers,
                timeout=timeout,
                client=http,
                provider_id=provider_id,
                parallel=parallel,
            )
            for provider_id, model_id, provider in targets
        ]
    finally:
        if owns_client:
            http.close()


# ---------------------------------------------------------------------------
# Safe ``opencode reload`` helper
# ---------------------------------------------------------------------------


def _coerce_output(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def run_opencode_reload(
    *,
    executable: str = RELOAD_EXECUTABLE,
    cwd: str | Path | None = None,
    timeout: float = RELOAD_TIMEOUT,
    env: Mapping[str, str] | None = None,
) -> ReloadResult:
    """Run ``opencode reload`` via ``subprocess.run`` without a shell.

    Never raises for a missing binary, permission problem, timeout, or non-zero
    exit; everything is reported in the returned :class:`ReloadResult`.
    Exit codes ``127`` (executable not found), ``126`` (could not execute), and
    ``124`` (timed out) follow common shell conventions.
    """
    timeout = _validate_timeout(timeout)
    command = [str(executable), "reload"]
    command_tuple = tuple(command)
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            cwd=str(cwd) if cwd is not None else None,
            env=dict(env) if env is not None else None,
            shell=False,
        )
    except FileNotFoundError:
        message = f"opencode executable not found: {command[0]!r}"
        return ReloadResult(
            command=command_tuple, exit_code=127, stdout="", stderr=message, error=message
        )
    except subprocess.TimeoutExpired as exc:
        stdout = _coerce_output(exc.stdout)
        stderr = _coerce_output(exc.stderr)
        message = f"`{' '.join(command)}` timed out after {timeout:g}s"
        stderr = f"{stderr}\n{message}" if stderr else message
        return ReloadResult(
            command=command_tuple,
            exit_code=124,
            stdout=stdout,
            stderr=stderr,
            timed_out=True,
            error=message,
        )
    except OSError as exc:
        message = f"could not run {command[0]!r}: {exc}"
        return ReloadResult(
            command=command_tuple, exit_code=126, stdout="", stderr=message, error=message
        )

    return ReloadResult(
        command=command_tuple,
        exit_code=int(completed.returncode),
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
    )
