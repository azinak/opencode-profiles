"""Data models and validation helpers for OpenCode v2 providers and profiles.

OpenCode v2 provider entries (the ``providers`` object in ``opencode.json``)
look like this::

    "providers": {
      "example": {
        "name": "Example AI",
        "package": "@opencode/ai/providers/openai/responses",
        "settings": {"baseURL": "https://api.example.com/v1", "apiKey": "..."},
        "headers": {"User-Agent": "opencode/2.5.1"},
        "models": {
          "<model_id>": {"name": "...", "limit": {"output": 16384}}
        }
      }
    }

Notes on the schema rules enforced here:

* ``headers`` is a sibling of ``settings`` and must never be placed inside it.
* Output-token limits live in ``limit.output``. A per-model ``body.max_tokens``
  is never generated (OpenCode already sends ``max_completion_tokens``) and is
  rejected by validation.
* Model IDs may contain ``/`` characters (for example
  ``deepseek-ai/DeepSeek-V4.1-Flash``); a model reference is split on the
  *first* ``/`` into ``<provider_id>/<model_id>``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping
from urllib.parse import urlparse

PACKAGE_OPENAI_COMPATIBLE = "@opencode/ai/providers/openai-compatible"
PACKAGE_OPENAI_RESPONSES = "@opencode/ai/providers/openai/responses"
PACKAGE_ANTHROPIC = "@opencode/ai/providers/anthropic"

PROVIDER_PACKAGES: tuple[str, ...] = (
    PACKAGE_OPENAI_COMPATIBLE,
    PACKAGE_OPENAI_RESPONSES,
    PACKAGE_ANTHROPIC,
)

PROFILE_FORMAT_VERSION = 1

_PROVIDER_KEYS = frozenset({"name", "package", "settings", "headers", "models"})
_SETTINGS_KEYS = frozenset({"baseURL", "apiKey"})
_MODEL_KEYS = frozenset({"name", "limit"})
_LIMIT_KEYS = frozenset({"output"})
_PROFILE_KEYS = frozenset({"version", "name", "description", "model", "providers"})


class ProfileValidationError(ValueError):
    """Raised when a profile (or a provider payload) fails schema validation."""

    def __init__(self, errors: Iterable[str]):
        self.errors = list(errors)
        super().__init__("invalid profile: " + "; ".join(self.errors))


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_http_url(value: str) -> bool:
    if any(ch.isspace() for ch in value):
        return False
    parsed = urlparse(value)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _split_model_ref(model_ref: str) -> tuple[str, str]:
    provider_id, sep, model_id = model_ref.partition("/")
    if not sep:
        return provider_id, ""
    return provider_id, model_id


def format_model_ref(provider_id: str, model_id: str) -> str:
    """Build the ``<provider_id>/<model_id>`` reference used by root ``model``."""
    return f"{provider_id}/{model_id}"


def parse_model_ref(model_ref: Any) -> tuple[str, str]:
    """Split ``<provider_id>/<model_id>`` on the first ``/``.

    Model IDs themselves may contain slashes, so everything after the first
    separator belongs to the model ID.
    """
    if not isinstance(model_ref, str) or "/" not in model_ref:
        raise ValueError(f"must be '<provider_id>/<model_id>'; got {model_ref!r}")
    provider_id, model_id = _split_model_ref(model_ref)
    if not provider_id.strip() or not model_id.strip():
        raise ValueError(f"must be '<provider_id>/<model_id>'; got {model_ref!r}")
    return provider_id, model_id


def validate_provider_payload(
    provider_id: Any, payload: Any, *, prefix: str | None = None
) -> list[str]:
    """Validate a single v2 provider entry, returning a list of error messages."""
    where = prefix or f"providers.{provider_id}"
    errors: list[str] = []

    if not _is_nonempty_str(provider_id):
        errors.append(f"{where}: provider id must be a non-empty string")
    if not isinstance(payload, dict):
        errors.append(f"{where}: must be a JSON object")
        return errors

    extra = sorted(set(payload) - _PROVIDER_KEYS)
    if extra:
        errors.append(
            f"{where}: unexpected key(s) {', '.join(map(repr, extra))}; "
            "allowed keys are name, package, settings, headers, models"
        )

    if not _is_nonempty_str(payload.get("name")):
        errors.append(f"{where}.name: required non-empty string")

    package = payload.get("package")
    if package not in PROVIDER_PACKAGES:
        errors.append(
            f"{where}.package: must be one of {', '.join(PROVIDER_PACKAGES)}; got {package!r}"
        )

    settings = payload.get("settings")
    if not isinstance(settings, dict):
        errors.append(f"{where}.settings: required JSON object with baseURL and apiKey")
    else:
        if "headers" in settings:
            errors.append(
                f"{where}.settings.headers: 'headers' must be a sibling of 'settings', "
                "not inside 'settings'"
            )
        extra_settings = sorted(set(settings) - _SETTINGS_KEYS - {"headers"})
        if extra_settings:
            errors.append(
                f"{where}.settings: unexpected key(s) {', '.join(map(repr, extra_settings))}; "
                "allowed keys are baseURL, apiKey"
            )
        base_url = settings.get("baseURL")
        if not _is_nonempty_str(base_url):
            errors.append(f"{where}.settings.baseURL: required non-empty string")
        elif not _is_http_url(base_url):
            errors.append(
                f"{where}.settings.baseURL: must be an http:// or https:// URL; got {base_url!r}"
            )
        if not _is_nonempty_str(settings.get("apiKey")):
            errors.append(f"{where}.settings.apiKey: required non-empty string")

    if "headers" in payload:
        headers = payload["headers"]
        if not isinstance(headers, dict):
            errors.append(
                f"{where}.headers: must be a JSON object mapping header names to strings"
            )
        else:
            for header_name, header_value in headers.items():
                if not _is_nonempty_str(header_name):
                    errors.append(f"{where}.headers: header names must be non-empty strings")
                if not isinstance(header_value, str):
                    errors.append(f"{where}.headers.{header_name}: must be a string")

    models = payload.get("models")
    if not isinstance(models, dict):
        errors.append(f"{where}.models: required JSON object keyed by model ID")
    elif not models:
        errors.append(f"{where}.models: must define at least one model")
    else:
        for model_id, entry in models.items():
            model_where = f"{where}.models.{model_id}"
            if not _is_nonempty_str(model_id):
                errors.append(f"{where}.models: model IDs must be non-empty strings")
                continue
            if not isinstance(entry, dict):
                errors.append(f"{model_where}: must be a JSON object")
                continue

            extra_model = sorted(set(entry) - _MODEL_KEYS)
            if "body" in entry:
                errors.append(
                    f"{model_where}.body: not allowed; use limit.output for output-token limits "
                    "(OpenCode already sends max_completion_tokens)"
                )
                extra_model.remove("body")
            if extra_model:
                errors.append(
                    f"{model_where}: unexpected key(s) {', '.join(map(repr, extra_model))}; "
                    "allowed keys are name, limit"
                )

            if not _is_nonempty_str(entry.get("name")):
                errors.append(f"{model_where}.name: required non-empty string")

            if "limit" in entry:
                limit = entry["limit"]
                if not isinstance(limit, dict):
                    errors.append(
                        f"{model_where}.limit: must be a JSON object with a positive integer 'output'"
                    )
                else:
                    extra_limit = sorted(set(limit) - _LIMIT_KEYS)
                    if extra_limit:
                        errors.append(
                            f"{model_where}.limit: unexpected key(s) "
                            f"{', '.join(map(repr, extra_limit))}; allowed key is output"
                        )
                    output = limit.get("output")
                    if isinstance(output, bool) or not isinstance(output, int) or output <= 0:
                        errors.append(
                            f"{model_where}.limit.output: must be a positive integer; got {output!r}"
                        )

    return errors


def validate_profile_payload(data: Any) -> list[str]:
    """Validate the raw on-disk profile JSON object."""
    if not isinstance(data, dict):
        return ["profile: must be a JSON object"]

    errors: list[str] = []
    extra = sorted(set(data) - _PROFILE_KEYS)
    if extra:
        errors.append(
            f"profile: unexpected key(s) {', '.join(map(repr, extra))}; "
            "allowed keys are version, name, description, model, providers"
        )
    version = data.get("version", PROFILE_FORMAT_VERSION)
    if version != PROFILE_FORMAT_VERSION:
        errors.append(
            f"version: unsupported profile version {version!r}; expected {PROFILE_FORMAT_VERSION}"
        )
    if not _is_nonempty_str(data.get("name")):
        errors.append("name: required non-empty string")
    if not isinstance(data.get("description", ""), str):
        errors.append("description: must be a string")

    model = data.get("model")
    try:
        provider_id, model_id = parse_model_ref(model)
    except ValueError as exc:
        errors.append(f"model: {exc}")
        provider_id, model_id = "", ""

    providers = data.get("providers")
    if not isinstance(providers, dict):
        errors.append("providers: required JSON object keyed by provider ID")
        return errors
    if not providers:
        errors.append("providers: at least one provider is required")
        return errors

    for pid, payload in providers.items():
        errors.extend(validate_provider_payload(pid, payload))

    if provider_id:
        provider = providers.get(provider_id)
        if not isinstance(provider, dict):
            errors.append(
                f"model: references provider {provider_id!r}, which is not defined in this profile"
            )
        else:
            models = provider.get("models")
            if isinstance(models, dict) and model_id not in models:
                errors.append(
                    f"model: references model {model_id!r}, which is not defined for provider "
                    f"{provider_id!r}"
                )
    return errors


@dataclass
class ModelConfig:
    """A single model under a provider, serialized as ``{name, limit?}``."""

    name: str
    output_limit: int | None = None

    def to_v2(self) -> dict[str, Any]:
        """Serialize to the v2 model entry. Never emits ``body.max_tokens``."""
        payload: dict[str, Any] = {"name": self.name}
        if self.output_limit is not None:
            payload["limit"] = {"output": self.output_limit}
        return payload

    @classmethod
    def from_v2(cls, payload: Mapping[str, Any]) -> "ModelConfig":
        """Build from an already-validated v2 model entry."""
        limit = payload.get("limit")
        output_limit: int | None = None
        if isinstance(limit, Mapping):
            output_limit = limit.get("output")
        return cls(name=payload["name"], output_limit=output_limit)


@dataclass
class ProviderConfig:
    """A v2 provider entry (without its ID, which is the key in ``providers``)."""

    name: str
    package: str
    base_url: str
    api_key: str
    models: dict[str, ModelConfig] = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)

    def to_v2(self) -> dict[str, Any]:
        """Serialize to the v2 provider entry with headers as a sibling of settings."""
        payload: dict[str, Any] = {
            "name": self.name,
            "package": self.package,
            "settings": {"baseURL": self.base_url, "apiKey": self.api_key},
        }
        if self.headers:
            payload["headers"] = dict(self.headers)
        payload["models"] = {mid: model.to_v2() for mid, model in self.models.items()}
        return payload

    def validation_errors(self, provider_id: str, *, prefix: str | None = None) -> list[str]:
        return validate_provider_payload(provider_id, self.to_v2(), prefix=prefix)

    @classmethod
    def from_v2(cls, payload: Mapping[str, Any]) -> "ProviderConfig":
        """Build from an already-validated v2 provider entry."""
        settings = payload.get("settings") or {}
        models_raw = payload.get("models") or {}
        headers_raw = payload.get("headers") or {}
        return cls(
            name=payload["name"],
            package=payload["package"],
            base_url=settings["baseURL"],
            api_key=settings["apiKey"],
            models={mid: ModelConfig.from_v2(entry) for mid, entry in models_raw.items()},
            headers=dict(headers_raw),
        )


@dataclass
class Profile:
    """A named set of providers plus the model to activate.

    ``model`` is the full reference ``"<provider_id>/<model_id>"``. Provider
    IDs become the keys under ``providers`` when the profile is merged into an
    ``opencode.json``.
    """

    name: str
    model: str
    providers: dict[str, ProviderConfig] = field(default_factory=dict)
    description: str = ""

    @property
    def active_provider_id(self) -> str:
        return _split_model_ref(self.model)[0]

    @property
    def active_model_id(self) -> str:
        return _split_model_ref(self.model)[1]

    def validation_errors(self) -> list[str]:
        errors: list[str] = []
        if not _is_nonempty_str(self.name):
            errors.append("name: required non-empty string")
        if not isinstance(self.description, str):
            errors.append("description: must be a string")

        provider_id, model_id = "", ""
        try:
            provider_id, model_id = parse_model_ref(self.model)
        except ValueError as exc:
            errors.append(f"model: {exc}")

        if not isinstance(self.providers, dict) or not self.providers:
            errors.append("providers: at least one provider is required")
            return errors

        for pid, provider in self.providers.items():
            if not _is_nonempty_str(pid):
                errors.append("providers: provider IDs must be non-empty strings")
                continue
            if not isinstance(provider, ProviderConfig):
                errors.append(f"providers.{pid}: must be a ProviderConfig")
                continue
            errors.extend(provider.validation_errors(pid))

        if provider_id:
            provider = self.providers.get(provider_id)
            if not isinstance(provider, ProviderConfig):
                errors.append(
                    f"model: references provider {provider_id!r}, which is not defined in this profile"
                )
            elif model_id not in provider.models:
                errors.append(
                    f"model: references model {model_id!r}, which is not defined for provider "
                    f"{provider_id!r}"
                )
        return errors

    def validate(self) -> None:
        """Raise :class:`ProfileValidationError` if the profile is invalid."""
        errors = self.validation_errors()
        if errors:
            raise ProfileValidationError(errors)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the on-disk profile format (after validating)."""
        self.validate()
        return {
            "version": PROFILE_FORMAT_VERSION,
            "name": self.name,
            "description": self.description,
            "model": self.model,
            "providers": {pid: provider.to_v2() for pid, provider in self.providers.items()},
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Profile":
        """Parse and validate the on-disk profile format."""
        errors = validate_profile_payload(data)
        if errors:
            raise ProfileValidationError(errors)
        providers = {
            pid: ProviderConfig.from_v2(payload) for pid, payload in data["providers"].items()
        }
        return cls(
            name=data["name"],
            description=data.get("description", ""),
            model=data["model"],
            providers=providers,
        )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class ProbeResult:
    """Result of probing a provider or model for reachability/authentication.

    Used by :mod:`opencode_profiles.discovery` (Phase 2); stored here so the
    core models stay in one place.
    """

    provider_id: str
    model_id: str | None = None
    ok: bool = False
    status_code: int | None = None
    # Total elapsed time for the attempt in ms. For a successful streaming
    # probe we stop at the first token, so latency_ms == ttft_ms there.
    latency_ms: float | None = None
    error: str | None = None
    checked_at: str = field(default_factory=_utc_now_iso)
    # Classification, see opencode_profiles.discovery.PROBE_STATUSES.
    status: str = "error"
    # Time to first content token in ms (only set when a token arrived).
    ttft_ms: float | None = None
    # Provider package and wire protocol that produced this result.
    package: str | None = None
    protocol: str | None = None
    endpoint: str | None = None

    @property
    def model_ref(self) -> str:
        return format_model_ref(self.provider_id, self.model_id) if self.model_id else self.provider_id
