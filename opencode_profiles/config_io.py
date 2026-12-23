"""Safe read / validate / merge / atomic-write for OpenCode v2 ``opencode.json``.

Design goals
------------
* Strictly follow the OpenCode v2 schema: root ``$schema``, ``providers``,
  ``model``; each provider has ``name``, ``package``, ``settings`` (with
  ``baseURL``/``apiKey``), optional ``headers`` as a *sibling* of ``settings``,
  and ``models`` with ``name`` and optional ``limit.output``.
* Never lose user data: unrelated top-level keys (``mcp``, ``permissions``,
  ``skills``, ...), unrelated v2 providers, and legacy ``provider`` entries are
  preserved untouched. Legacy entries are never migrated automatically.
* Never write without a preview: :func:`plan_apply` computes the merged config
  and a unified diff without touching the filesystem; :func:`apply_plan` then
  creates a timestamped backup (if the file exists) and writes atomically with
  ``0600`` permissions.
* Be defensive about concurrent edits: a plan records a digest of the file it
  was built from and refuses to apply if the file changed in the meantime.
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping

from .models import (
    PACKAGE_ANTHROPIC,
    PACKAGE_OPENAI_COMPATIBLE,
    PACKAGE_OPENAI_RESPONSES,
    PROVIDER_PACKAGES,
    ModelConfig,
    Profile,
    ProfileValidationError,
    ProviderConfig,
    parse_model_ref,
    validate_provider_payload,
)

__all__ = [
    "SCHEMA_URL",
    "CONFIG_FILENAME",
    "MAX_BACKUPS",
    "PACKAGE_OPENAI_COMPATIBLE",
    "PACKAGE_OPENAI_RESPONSES",
    "PACKAGE_ANTHROPIC",
    "PROVIDER_PACKAGES",
    "LEGACY_NPM_PACKAGES",
    "ConfigError",
    "ConfigReadError",
    "ConfigValidationError",
    "StalePlanError",
    "LegacyProvider",
    "ApplyPlan",
    "ApplyResult",
    "global_config_path",
    "project_config_path",
    "config_path_for",
    "read_config",
    "validate_config",
    "validate_or_raise",
    "merge_profile",
    "format_config",
    "unified_diff",
    "plan_apply",
    "create_backup",
    "rotate_backups",
    "atomic_write_text",
    "atomic_write_json",
    "apply_plan",
    "apply_profile",
    "detect_legacy_providers",
    "migrate_legacy_providers",
    "plan_legacy_migration",
]

SCHEMA_URL = "https://opencode.ai/config.json"
CONFIG_FILENAME = "opencode.json"
MAX_BACKUPS = 10

# Legacy v1 ``provider`` entries use ``@ai-sdk/...`` npm packages; map them to
# the equivalent OpenCode v2 package names during an explicit migration.
LEGACY_NPM_PACKAGES: dict[str, str] = {
    "@ai-sdk/openai-compatible": PACKAGE_OPENAI_COMPATIBLE,
    "@ai-sdk/openai": PACKAGE_OPENAI_RESPONSES,
    "@ai-sdk/openai-responses": PACKAGE_OPENAI_RESPONSES,
    "@ai-sdk/anthropic": PACKAGE_ANTHROPIC,
}

Scope = Literal["global", "project"]

_MISSING = object()


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ConfigError(Exception):
    """Base class for configuration errors."""


class ConfigReadError(ConfigError):
    """An existing config file could not be read or parsed as a JSON object."""


class ConfigValidationError(ConfigError):
    """A config (or profile merged into it) failed v2 schema validation."""

    def __init__(self, errors: Iterable[str], *, source: str | Path | None = None):
        self.errors = list(errors)
        self.source = str(source) if source is not None else None
        prefix = f"{self.source}: " if self.source else ""
        super().__init__(prefix + "invalid OpenCode config: " + "; ".join(self.errors))


class StalePlanError(ConfigError):
    """The target config changed on disk after the plan was created."""


# ---------------------------------------------------------------------------
# Target paths
# ---------------------------------------------------------------------------


def global_config_path(home: str | Path | None = None) -> Path:
    """Return the global target: ``~/.config/opencode/opencode.json``.

    ``home`` overrides the user's home directory (used by tests so the real
    ``~/.config/opencode/opencode.json`` is never touched).
    """
    base = Path(home).expanduser() if home is not None else Path.home()
    return base / ".config" / "opencode" / CONFIG_FILENAME


def project_config_path(project_dir: str | Path) -> Path:
    """Return the project-local target: ``<project_dir>/opencode.json``."""
    return Path(project_dir).expanduser() / CONFIG_FILENAME


def config_path_for(
    scope: Scope,
    *,
    project_dir: str | Path | None = None,
    home: str | Path | None = None,
) -> Path:
    """Resolve a target path for ``scope`` ``"global"`` or ``"project"``."""
    if scope == "global":
        return global_config_path(home)
    if scope == "project":
        if project_dir is None:
            raise ValueError("project_dir is required when scope is 'project'")
        return project_config_path(project_dir)
    raise ValueError(f"unknown scope {scope!r}; expected 'global' or 'project'")


# ---------------------------------------------------------------------------
# Reading and validation
# ---------------------------------------------------------------------------


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ConfigReadError(f"cannot read {path}: {exc}") from exc


def _parse_config_text(text: str, path: Path) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigReadError(
            f"{path} is not valid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})"
        ) from exc
    if not isinstance(data, dict):
        raise ConfigReadError(
            f"{path} must contain a JSON object at the top level, got {type(data).__name__}"
        )
    return data


def read_config(path: str | Path, *, missing_ok: bool = True) -> dict[str, Any]:
    """Read an ``opencode.json`` file.

    Returns ``{}`` when the file is missing and ``missing_ok`` is true. Raises
    :class:`ConfigReadError` for unreadable files, invalid JSON, or a non-object
    root. The returned dict is not schema-validated; use :func:`validate_config`.
    """
    path = Path(path)
    text = _read_text(path)
    if text is None:
        if missing_ok:
            return {}
        raise ConfigReadError(f"config file not found: {path}")
    return _parse_config_text(text, path)


def _legacy_providers(data: Mapping[str, Any]) -> dict[str, Any]:
    legacy = data.get("provider")
    return legacy if isinstance(legacy, dict) else {}


def validate_config(data: Any, *, require_schema: bool = True) -> list[str]:
    """Validate a full OpenCode v2 config object.

    Returns a list of human-readable error messages (empty when valid). Unknown
    *root* keys are allowed because v2 configs carry arbitrary unrelated
    sections (``mcp``, ``permissions``, ``skills``, ...) and legacy ``provider``
    entries that must be preserved untouched.
    """
    if not isinstance(data, dict):
        return ["config: root must be a JSON object"]

    errors: list[str] = []

    schema = data.get("$schema", _MISSING)
    if schema is _MISSING:
        if require_schema:
            errors.append(f"$schema: missing required root key (expected {SCHEMA_URL!r})")
    elif schema != SCHEMA_URL:
        errors.append(f"$schema: must be {SCHEMA_URL!r}; got {schema!r}")

    legacy_raw = data.get("provider", _MISSING)
    if legacy_raw is not _MISSING and not isinstance(legacy_raw, dict):
        errors.append("provider: legacy 'provider' must be a JSON object when present")
    legacy = _legacy_providers(data)

    providers_raw = data.get("providers", _MISSING)
    providers: dict[str, Any] = {}
    if providers_raw is _MISSING:
        errors.append("providers: missing required root key (JSON object keyed by provider ID)")
    elif not isinstance(providers_raw, dict):
        errors.append("providers: must be a JSON object keyed by provider ID")
    else:
        providers = providers_raw
        for provider_id, entry in providers.items():
            errors.extend(validate_provider_payload(provider_id, entry))

    if "model" in data:
        model_ref = data["model"]
        try:
            provider_id, model_id = parse_model_ref(model_ref)
        except ValueError as exc:
            errors.append(f"model: {exc}")
        else:
            if provider_id in providers:
                entry = providers[provider_id]
                models = entry.get("models") if isinstance(entry, dict) else None
                if isinstance(models, dict) and model_id not in models:
                    errors.append(
                        f"model: {model_ref!r} references model {model_id!r}, which is not "
                        f"defined for provider {provider_id!r}"
                    )
            elif provider_id in legacy:
                entry = legacy[provider_id]
                models = entry.get("models") if isinstance(entry, dict) else None
                if isinstance(models, dict) and models and model_id not in models:
                    errors.append(
                        f"model: {model_ref!r} references model {model_id!r}, which is not "
                        f"defined for legacy provider {provider_id!r}"
                    )
            else:
                errors.append(
                    f"model: {model_ref!r} references unknown provider {provider_id!r} "
                    "(not in 'providers' or legacy 'provider')"
                )

    return errors


def validate_or_raise(
    data: Any, *, source: str | Path | None = None, require_schema: bool = True
) -> None:
    """Raise :class:`ConfigValidationError` if :func:`validate_config` finds errors."""
    errors = validate_config(data, require_schema=require_schema)
    if errors:
        raise ConfigValidationError(errors, source=source)


# ---------------------------------------------------------------------------
# Legacy v1 ``provider`` detection and opt-in migration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LegacyProvider:
    """A legacy v1 ``provider`` entry discovered in an existing config.

    Detection is read-only: nothing is removed or migrated automatically.
    ``api_key`` is excluded from ``repr`` so it cannot leak in logs/dialogs.
    """

    provider_id: str
    npm: str | None
    name: str
    package: str
    base_url: str
    api_key: str = field(repr=False)
    headers: dict[str, str] = field(default_factory=dict)
    models: dict[str, ModelConfig] = field(default_factory=dict)
    issues: tuple[str, ...] = ()
    already_migrated: bool = False

    @property
    def migratable(self) -> bool:
        return not self.issues and not self.already_migrated

    @property
    def package_label(self) -> str:
        return self.package.rsplit("/", 1)[-1]

    def to_provider_config(self) -> ProviderConfig:
        """Convert to a v2 :class:`ProviderConfig` (caller should check ``migratable``)."""
        return ProviderConfig(
            name=self.name,
            package=self.package,
            base_url=self.base_url,
            api_key=self.api_key,
            models=dict(self.models),
            headers=dict(self.headers),
        )


def _legacy_package_for(npm: str | None, provider_id: str) -> str | None:
    """Map a legacy ``npm`` package to a v2 package, or ``None`` when unknown.

    Only known ``@ai-sdk/...`` packages are mapped; an entry without ``npm`` at
    all falls back to a package guessed from the provider ID. Unknown explicit
    packages return ``None`` so detection can flag them instead of guessing.
    """
    if npm:
        lowered = npm.strip().lower()
        if lowered in LEGACY_NPM_PACKAGES:
            return LEGACY_NPM_PACKAGES[lowered]
        return None
    lowered_id = provider_id.strip().lower()
    if lowered_id == "anthropic":
        return PACKAGE_ANTHROPIC
    if lowered_id == "openai":
        return PACKAGE_OPENAI_RESPONSES
    return PACKAGE_OPENAI_COMPATIBLE


def detect_legacy_providers(data: Mapping[str, Any] | None) -> list[LegacyProvider]:
    """Detect legacy v1 ``"provider"`` entries in an existing config object.

    Supports the v1 shape ``provider.<id> = {npm, name, options: {baseURL,
    apiKey, headers?}, models: {...}}`` where ``npm`` is typically
    ``@ai-sdk/openai-compatible``, ``@ai-sdk/openai`` or ``@ai-sdk/anthropic``.
    Returns one :class:`LegacyProvider` per entry in file order; entries with
    missing/invalid fields or an ID already present in v2 ``"providers"`` carry
    ``issues`` and are not migratable until fixed. Never mutates ``data``.
    """
    if not isinstance(data, Mapping):
        return []
    raw = data.get("provider")
    if not isinstance(raw, Mapping):
        return []
    existing_providers = data.get("providers")
    if not isinstance(existing_providers, Mapping):
        existing_providers = {}

    found: list[LegacyProvider] = []
    for raw_id, entry in raw.items():
        provider_id = raw_id if isinstance(raw_id, str) and raw_id.strip() else str(raw_id)
        issues: list[str] = []
        if not isinstance(raw_id, str) or not raw_id.strip():
            issues.append("provider ID must be a non-empty string")
        if not isinstance(entry, Mapping):
            entry = {}
            issues.append("entry must be a JSON object")

        npm_raw = entry.get("npm")
        npm: str | None = None
        if isinstance(npm_raw, str) and npm_raw.strip():
            npm = npm_raw.strip()
        elif npm_raw is not None:
            issues.append("npm must be a string when present")

        name_raw = entry.get("name")
        name = name_raw.strip() if isinstance(name_raw, str) and name_raw.strip() else provider_id

        options = entry.get("options")
        if options is None:
            options = {}
        elif not isinstance(options, Mapping):
            issues.append("options must be a JSON object")
            options = {}

        base_raw = options.get("baseURL", options.get("baseUrl"))
        base_url = base_raw.strip() if isinstance(base_raw, str) else ""
        if not base_url:
            issues.append("options.baseURL is required")

        key_raw = options.get("apiKey", options.get("api_key"))
        api_key = key_raw.strip() if isinstance(key_raw, str) else ""
        if not api_key:
            issues.append("options.apiKey is required")

        headers: dict[str, str] = {}
        for candidate_headers in (entry.get("headers"), options.get("headers")):
            if isinstance(candidate_headers, Mapping):
                for header_name, header_value in candidate_headers.items():
                    if isinstance(header_name, str) and header_name.strip() and isinstance(header_value, str):
                        headers[header_name] = header_value

        models: dict[str, ModelConfig] = {}
        raw_models = entry.get("models")
        if not isinstance(raw_models, Mapping) or not raw_models:
            issues.append("models: at least one legacy model is required")
        else:
            for raw_model_id, model_payload in raw_models.items():
                if not isinstance(raw_model_id, str) or not raw_model_id.strip():
                    issues.append("models: model IDs must be non-empty strings")
                    continue
                model_id = raw_model_id
                if isinstance(model_payload, Mapping):
                    model_name = model_payload.get("name")
                    if not isinstance(model_name, str) or not model_name.strip():
                        model_name = model_id
                    output_limit: int | None = None
                    limit = model_payload.get("limit")
                    if isinstance(limit, Mapping):
                        output = limit.get("output")
                        if isinstance(output, int) and not isinstance(output, bool) and output > 0:
                            output_limit = output
                    models[model_id] = ModelConfig(name=model_name, output_limit=output_limit)
                elif isinstance(model_payload, str) and model_payload.strip():
                    models[model_id] = ModelConfig(name=model_payload.strip())
                else:
                    models[model_id] = ModelConfig(name=model_id)

        package = _legacy_package_for(npm, provider_id)
        if package is None:
            supported = ", ".join(sorted(LEGACY_NPM_PACKAGES))
            issues.append(
                f"npm package {npm!r} has no known v2 equivalent "
                f"(supported legacy packages: {supported})"
            )

        already_migrated = False
        if provider_id in existing_providers:
            existing_v2 = existing_providers[provider_id]
            candidate_v2 = ProviderConfig(
                name=name,
                package=package or PACKAGE_OPENAI_COMPATIBLE,
                base_url=base_url,
                api_key=api_key,
                models=dict(models),
                headers=dict(headers),
            ).to_v2()
            if not issues and existing_v2 == candidate_v2:
                # The user already migrated this entry but kept the legacy copy.
                already_migrated = True
            else:
                issues.append(
                    f"provider ID {provider_id!r} is already defined in 'providers'; "
                    "remove or rename the v2 entry first"
                )

        found.append(
            LegacyProvider(
                provider_id=provider_id,
                npm=npm,
                name=name,
                package=package or PACKAGE_OPENAI_COMPATIBLE,
                base_url=base_url,
                api_key=api_key,
                headers=headers,
                models=models,
                issues=tuple(issues),
                already_migrated=already_migrated,
            )
        )
    return found


def migrate_legacy_providers(
    data: Mapping[str, Any],
    selected_ids: Iterable[str] | None = None,
    *,
    remove_from_legacy: bool = False,
) -> dict[str, Any]:
    """Return a copy of ``data`` with selected legacy providers copied to ``providers``.

    Only explicitly selected IDs are migrated (``None`` selects every
    migratable entry). Legacy entries are kept untouched unless
    ``remove_from_legacy=True`` is passed; nothing is deleted automatically.
    The result is validated as a v2 config and ``$schema`` is set.
    """
    if not isinstance(data, Mapping):
        raise ConfigValidationError(["config: root must be a JSON object"])
    candidates = detect_legacy_providers(data)
    if not candidates:
        raise ConfigValidationError(["no legacy 'provider' entries found to migrate"])
    by_id = {candidate.provider_id: candidate for candidate in candidates}

    if selected_ids is None:
        selected = [candidate.provider_id for candidate in candidates if candidate.migratable]
        if not selected:
            details = [
                f"provider.{candidate.provider_id}: {issue}"
                for candidate in candidates
                for issue in candidate.issues
            ]
            raise ConfigValidationError(details or ["no migratable legacy providers"])
    else:
        selected = []
        for raw_id in selected_ids:
            if raw_id not in selected:
                selected.append(raw_id)
        errors: list[str] = []
        for provider_id in selected:
            candidate = by_id.get(provider_id)
            if candidate is None:
                errors.append(f"provider.{provider_id}: not a legacy 'provider' entry")
            else:
                errors.extend(
                    f"provider.{provider_id}: {issue}" for issue in candidate.issues
                )
        if errors:
            raise ConfigValidationError(errors)
    if not selected:
        raise ConfigValidationError(["select at least one legacy provider to migrate"])

    merged: dict[str, Any] = copy.deepcopy(dict(data))
    merged["$schema"] = SCHEMA_URL
    providers = merged.get("providers")
    if providers is None:
        providers = {}
        merged["providers"] = providers
    elif not isinstance(providers, dict):
        raise ConfigValidationError(
            ["providers: existing value must be a JSON object to merge into"]
        )

    for provider_id in selected:
        candidate = by_id[provider_id]
        providers[provider_id] = candidate.to_provider_config().to_v2()

    if not merged.get("model"):
        for provider_id in selected:
            candidate = by_id[provider_id]
            if candidate.models:
                merged["model"] = f"{provider_id}/{next(iter(candidate.models))}"
                break

    if remove_from_legacy:
        legacy = merged.get("provider")
        if isinstance(legacy, dict):
            remaining = {key: value for key, value in legacy.items() if key not in selected}
            if remaining:
                merged["provider"] = remaining
            else:
                merged.pop("provider", None)

    validate_or_raise(merged)
    return merged


def plan_legacy_migration(
    target: str | Path,
    selected_ids: Iterable[str] | None = None,
    *,
    remove_from_legacy: bool = False,
) -> ApplyPlan:
    """Plan an opt-in legacy provider migration for an existing ``opencode.json``.

    Nothing is written. Apply the returned plan with :func:`apply_plan` (which
    backs up the old file first and writes atomically with ``0600``).
    """
    target = Path(target).expanduser()
    before_text = _read_text(target)
    if before_text is None:
        raise ConfigReadError(f"config file not found: {target}")
    before = _parse_config_text(before_text, target)
    after = migrate_legacy_providers(
        before, selected_ids, remove_from_legacy=remove_from_legacy
    )
    diff = unified_diff(
        before_text, format_config(after), filename=target.name or CONFIG_FILENAME
    )
    return ApplyPlan(
        target=target,
        before=before,
        after=after,
        diff=diff,
        existed=True,
        before_digest=_digest(before_text),
    )


# ---------------------------------------------------------------------------
# Merging
# ---------------------------------------------------------------------------


def merge_profile(
    existing: Mapping[str, Any] | None, profile: Profile, *, activate: bool = True
) -> dict[str, Any]:
    """Merge ``profile`` into ``existing`` and return a new validated config dict.

    * ``$schema`` is set to :data:`SCHEMA_URL`.
    * Each provider in the profile is upserted into ``providers`` (replacing an
      entry with the same ID, keeping all other entries untouched).
    * ``model`` is set to ``profile.model`` when ``activate`` is true (or when
      the existing config has no ``model``); otherwise the existing selection
      is kept.
    * Every other top-level key, including legacy ``provider`` entries, is
      preserved as-is. No migration is performed.
    * The result is validated before being returned.

    ``existing`` is never mutated.
    """
    if existing is not None and not isinstance(existing, Mapping):
        raise ConfigValidationError(["config: root must be a JSON object"])
    try:
        profile.validate()
    except ProfileValidationError as exc:
        raise ConfigValidationError(exc.errors) from exc

    merged: dict[str, Any] = copy.deepcopy(dict(existing)) if existing else {}
    merged["$schema"] = SCHEMA_URL

    providers = merged.get("providers")
    if providers is None:
        providers = {}
        merged["providers"] = providers
    elif not isinstance(providers, dict):
        raise ConfigValidationError(
            ["providers: existing value must be a JSON object to merge into"]
        )
    for provider_id, provider in profile.providers.items():
        providers[provider_id] = provider.to_v2()

    if activate or not merged.get("model"):
        merged["model"] = profile.model

    validate_or_raise(merged)
    return merged


# ---------------------------------------------------------------------------
# Diff preview
# ---------------------------------------------------------------------------


def format_config(data: Mapping[str, Any]) -> str:
    """Render config as pretty JSON with a trailing newline."""
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def unified_diff(before_text: str, after_text: str, *, filename: str = CONFIG_FILENAME) -> str:
    """Return a unified diff between two JSON texts ("" when identical).

    A missing before-file is rendered as ``/dev/null``.
    """
    fromfile = f"a/{filename}" if before_text else "/dev/null"
    lines = list(
        difflib.unified_diff(
            before_text.splitlines(),
            after_text.splitlines(),
            fromfile=fromfile,
            tofile=f"b/{filename}",
            lineterm="",
        )
    )
    return "\n".join(lines) + ("\n" if lines else "")


# ---------------------------------------------------------------------------
# Backups and atomic writes
# ---------------------------------------------------------------------------


def _next_backup_candidate(directory: Path, base_name: str) -> tuple[Path, int]:
    """Return the next free backup path for ``base_name`` and its numeric suffix.

    The unsuffixed name is suffix ``0``. Existing numeric siblings are scanned
    so a recreated unsuffixed name (after rotation removed it) never sorts as
    older than the ``-1``, ``-2``, ... backups that are still present.
    """
    highest = -1
    base = directory / base_name
    try:
        if base.exists():
            highest = 0
    except OSError:
        pass
    prefix = base_name + "-"
    try:
        entries = list(directory.iterdir())
    except OSError:
        entries = []
    for entry in entries:
        if not entry.name.startswith(prefix):
            continue
        suffix = entry.name[len(prefix) :]
        if suffix.isdigit():
            highest = max(highest, int(suffix))
    number = highest + 1
    candidate = base if number == 0 else directory / f"{base_name}-{number}"
    return candidate, number


def rotate_backups(path: Path, directory: Path, *, limit: int = MAX_BACKUPS) -> None:
    """Keep only the newest ``limit`` timestamped backups for ``path`` in ``directory``.

    Only files matching ``<path.name>.bak-<YYYYmmdd-HHMMSS>[-N]`` are rotated;
    legacy/unknown ``.bak*`` files are left untouched. Rotation is best-effort
    so a cleanup failure never breaks the backup that was just written.
    """
    prefix = f"{path.name}.bak-"
    pattern = re.compile(r"^(\d{8}-\d{6})(?:-(\d+))?$")
    entries: list[tuple[str, int, Path]] = []
    try:
        listing = list(directory.iterdir())
    except OSError:
        return
    for entry in listing:
        if not entry.name.startswith(prefix):
            continue
        suffix = entry.name[len(prefix) :]
        match = pattern.match(suffix)
        if match is None:
            continue
        try:
            if not entry.is_file():
                continue
        except OSError:
            continue
        entries.append((match.group(1), int(match.group(2) or 0), entry))
    entries.sort(key=lambda item: (item[0], item[1]))
    while len(entries) > max(0, limit):
        _, _, oldest = entries.pop(0)
        try:
            oldest.unlink()
        except OSError:
            pass


def create_backup(
    path: str | Path, *, timestamp: str | None = None, backup_dir: str | Path | None = None
) -> Path | None:
    """Copy ``path`` to ``<name>.bak-<YYYYmmdd-HHMMSS>`` next to it (or in ``backup_dir``).

    Returns ``None`` when ``path`` does not exist. Backups are exclusive-created
    with mode ``0600`` (they contain API keys); on a same-second collision a
    numeric suffix (``-1``, ``-2``, ...) is appended. Only the newest
    :data:`MAX_BACKUPS` (10) timestamped backups for this file are kept.
    The source file is never modified.
    """
    path = Path(path)
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ConfigError(f"cannot stat {path} for backup: {exc}") from exc
    if not path.is_file():
        raise ConfigError(f"cannot back up {path}: not a regular file")

    directory = Path(backup_dir) if backup_dir is not None else path.parent
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ConfigError(f"cannot create backup directory {directory}: {exc}") from exc

    ts = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    base_name = f"{path.name}.bak-{ts}"
    candidate, number = _next_backup_candidate(directory, base_name)
    while True:
        try:
            fd = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            break
        except FileExistsError:
            number = max(number + 1, 1)
            candidate = directory / f"{base_name}-{number}"
        except OSError as exc:
            raise ConfigError(f"cannot create backup {candidate}: {exc}") from exc

    try:
        with os.fdopen(fd, "wb") as dst:
            with open(path, "rb") as src:
                shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
        os.chmod(candidate, 0o600)
        os.utime(candidate, ns=(st.st_atime_ns, st.st_mtime_ns))
    except OSError as exc:
        try:
            candidate.unlink()
        except OSError:
            pass
        raise ConfigError(f"failed to write backup {candidate}: {exc}") from exc
    rotate_backups(path, directory)
    return candidate


def _fsync_directory(directory: Path) -> None:
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def atomic_write_text(path: str | Path, text: str, *, mode: int = 0o600) -> None:
    """Atomically replace ``path`` with ``text`` (temp file in same dir + rename).

    The temp file is created with ``mode`` (``0600`` by default) before any
    content is written, fsynced, then renamed over the target. On failure the
    temp file is removed and an existing target is left untouched.
    """
    path = Path(path).expanduser()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ConfigError(f"cannot create directory {path.parent}: {exc}") from exc

    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            fh = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
        except BaseException:
            os.close(fd)
            raise
        with fh:
            os.fchmod(fh.fileno(), mode)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        tmp_path = None  # renamed into place; nothing left to clean up
    except OSError as exc:
        raise ConfigError(f"failed to write {path}: {exc}") from exc
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
    _fsync_directory(path.parent)


def atomic_write_json(path: str | Path, data: Mapping[str, Any], *, mode: int = 0o600) -> None:
    """Atomically write ``data`` as pretty JSON with ``0600`` permissions."""
    atomic_write_text(path, format_config(data), mode=mode)


# ---------------------------------------------------------------------------
# Plan / apply
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ApplyPlan:
    """Result of :func:`plan_apply`: what would be written, without writing it."""

    target: Path
    before: dict[str, Any] | None
    after: dict[str, Any]
    diff: str
    existed: bool
    before_digest: str | None = field(default=None, repr=False)

    @property
    def has_changes(self) -> bool:
        """True when applying the plan would change the config's content."""
        return self.before != self.after


@dataclass(frozen=True)
class ApplyResult:
    """Result of :func:`apply_plan`."""

    target: Path
    changed: bool
    backup_path: Path | None = None
    diff: str = ""


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def plan_apply(target: str | Path, profile: Profile, *, activate: bool = True) -> ApplyPlan:
    """Compute the merged config and unified diff preview for applying ``profile``.

    Nothing is written and no backup is created. Raises :class:`ConfigReadError`
    if the existing target is unreadable/invalid JSON, and
    :class:`ConfigValidationError` if the merged result is not valid v2.
    """
    target = Path(target).expanduser()
    before_text = _read_text(target)
    existed = before_text is not None
    before: dict[str, Any] | None = None
    if existed:
        before = _parse_config_text(before_text, target)

    merged = merge_profile(before, profile, activate=activate)
    after_text = format_config(merged)
    if existed and merged == before:
        # Semantic no-op: do not propose reformatting the file.
        diff = ""
    else:
        diff = unified_diff(before_text or "", after_text, filename=target.name or CONFIG_FILENAME)

    return ApplyPlan(
        target=target,
        before=before,
        after=merged,
        diff=diff,
        existed=existed,
        before_digest=_digest(before_text) if existed else None,
    )


def apply_plan(plan: ApplyPlan) -> ApplyResult:
    """Apply a previously computed plan.

    * Refuses with :class:`StalePlanError` if the target changed since planning.
    * Does nothing when the plan has no changes.
    * Otherwise creates a timestamped backup if the target exists, then writes
      atomically with ``0600`` permissions.
    """
    current_text = _read_text(plan.target)
    if plan.existed:
        if current_text is None:
            raise StalePlanError(f"{plan.target} was removed after the plan was created")
        if _digest(current_text) != plan.before_digest:
            raise StalePlanError(f"{plan.target} changed after the plan was created; re-plan")
    elif current_text is not None:
        raise StalePlanError(f"{plan.target} was created after the plan was created; re-plan")

    if not plan.has_changes:
        return ApplyResult(target=plan.target, changed=False, backup_path=None, diff="")

    backup_path = create_backup(plan.target) if plan.existed else None
    atomic_write_json(plan.target, plan.after)
    return ApplyResult(
        target=plan.target, changed=True, backup_path=backup_path, diff=plan.diff
    )


def apply_profile(
    target: str | Path, profile: Profile, *, activate: bool = True
) -> ApplyResult:
    """Convenience: :func:`plan_apply` followed immediately by :func:`apply_plan`.

    For an interactive preview, call :func:`plan_apply` first, show
    ``plan.diff`` to the user, then call :func:`apply_plan` after confirmation.
    """
    return apply_plan(plan_apply(target, profile, activate=activate))
