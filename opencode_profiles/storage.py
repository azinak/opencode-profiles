"""Profile storage under ``~/.config/opencode-profiles/``.

Layout::

    ~/.config/opencode-profiles/          (0700)
      profiles/                           (0700)
        work.json                         (0600, one Profile)
        work.json.bak-20261223-184500     (0600, backup of previous version)

Rules
-----
* Directories are created/tightened to ``0700``; profile files and backups are
  always ``0600`` because they contain API keys.
* Writes are atomic (temp file in the same directory + rename).
* Saving over an existing profile always creates a timestamped backup first.
* Deleting a profile moves it to a timestamped backup instead of destroying it.
* Profile names are mapped to filesystem-safe slugs (``"Work Setup"`` ->
  ``work-setup.json``); the display name is preserved inside the file.
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from .config_io import MAX_BACKUPS, _next_backup_candidate, atomic_write_text, rotate_backups
from .models import Profile, ProfileValidationError

APP_DIR_NAME = "opencode-profiles"
PROFILES_DIR_NAME = "profiles"
PROFILE_SUFFIX = ".json"
API_KEY_PLACEHOLDER = "<API_KEY>"

__all__ = [
    "APP_DIR_NAME",
    "PROFILES_DIR_NAME",
    "PROFILE_SUFFIX",
    "MAX_BACKUPS",
    "API_KEY_PLACEHOLDER",
    "ProfileStorageError",
    "ProfileNotFoundError",
    "ProfileExistsError",
    "default_store_dir",
    "slugify_profile_name",
    "ProfileStore",
    "sanitize_profile",
    "sanitize_profile_json",
    "export_sanitized_profile",
    "exported_placeholder_providers",
    "import_profile",
    "import_profile_file",
]


class ProfileStorageError(Exception):
    """Base class for profile storage errors."""


class ProfileNotFoundError(ProfileStorageError):
    """No stored profile matches the requested name/slug."""


class ProfileExistsError(ProfileStorageError):
    """A profile with the same slug already exists and ``overwrite=False``."""


def default_store_dir(home: str | Path | None = None) -> Path:
    """Return ``<home>/.config/opencode-profiles`` (``home`` defaults to ``Path.home()``)."""
    base = Path(home).expanduser() if home is not None else Path.home()
    return base / ".config" / APP_DIR_NAME


def slugify_profile_name(name: str) -> str:
    """Map a display name to a slug usable as a filename.

    Lowercases, collapses runs of non-word characters to ``-`` and trims to
    ``[a-z0-9-]``-like characters (unicode letters/digits are kept).
    """
    if not isinstance(name, str):
        raise ProfileStorageError("profile name must be a string")
    slug = re.sub(r"[\W_]+", "-", name.strip().lower()).strip("-")
    if not slug:
        raise ProfileStorageError(f"profile name {name!r} does not contain any letters or digits")
    return slug


def _timestamp(timestamp: str | None) -> str:
    return timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")


class ProfileStore:
    """File-backed profile store. Pass ``root`` or ``home`` to relocate it (tests use tmp dirs)."""

    def __init__(self, root: str | Path | None = None, *, home: str | Path | None = None):
        if root is not None and home is not None:
            raise ValueError("pass either root or home, not both")
        self.root = Path(root).expanduser() if root is not None else default_store_dir(home)

    # -- paths -------------------------------------------------------------

    @property
    def profiles_dir(self) -> Path:
        return self.root / PROFILES_DIR_NAME

    def path_for(self, name: str) -> Path:
        """Return the JSON path for a profile display name or slug."""
        return self.profiles_dir / f"{slugify_profile_name(name)}{PROFILE_SUFFIX}"

    def backups_for(self, name: str) -> list[Path]:
        """Return backup files for a profile, oldest name first."""
        path = self.path_for(name)
        prefix = f"{path.name}.bak-"
        if not self.profiles_dir.is_dir():
            return []
        return sorted(
            entry
            for entry in self.profiles_dir.iterdir()
            if entry.is_file() and entry.name.startswith(prefix)
        )

    # -- directory / file helpers -------------------------------------------

    def _ensure_dirs(self) -> None:
        for directory in (self.root, self.profiles_dir):
            try:
                directory.mkdir(parents=True, exist_ok=True)
                os.chmod(directory, 0o700)
            except OSError as exc:
                raise ProfileStorageError(
                    f"cannot prepare storage directory {directory}: {exc}"
                ) from exc

    def _create_backup(self, path: Path, *, timestamp: str | None = None) -> Path:
        try:
            st = path.stat()
        except OSError as exc:
            raise ProfileStorageError(f"cannot stat {path} for backup: {exc}") from exc

        ts = _timestamp(timestamp)
        base_name = f"{path.name}.bak-{ts}"
        candidate, number = _next_backup_candidate(path.parent, base_name)
        while True:
            try:
                fd = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                break
            except FileExistsError:
                number = max(number + 1, 1)
                candidate = path.with_name(f"{base_name}-{number}")
            except OSError as exc:
                raise ProfileStorageError(f"cannot create backup {candidate}: {exc}") from exc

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
            raise ProfileStorageError(f"failed to write backup {candidate}: {exc}") from exc
        rotate_backups(path, path.parent)
        return candidate

    def _atomic_write(self, path: Path, text: str, *, mode: int = 0o600) -> None:
        tmp_path: Path | None = None
        try:
            fd, tmp_name = tempfile.mkstemp(
                dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
            )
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
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    # -- public API ----------------------------------------------------------

    def exists(self, name: str) -> bool:
        return self.path_for(name).is_file()

    def list_profiles(self) -> list[str]:
        """Return sorted slugs of stored profiles (backups and temp files excluded)."""
        if not self.profiles_dir.is_dir():
            return []
        slugs: list[str] = []
        for entry in self.profiles_dir.iterdir():
            name = entry.name
            if (
                entry.is_file()
                and name.endswith(PROFILE_SUFFIX)
                and not name.startswith(".")
            ):
                slugs.append(name[: -len(PROFILE_SUFFIX)])
        return sorted(slugs)

    def load(self, name: str) -> Profile:
        """Load a profile by display name or slug."""
        path = self.path_for(name)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise ProfileNotFoundError(f"profile not found: {name!r}") from None
        except OSError as exc:
            raise ProfileStorageError(f"cannot read profile file {path}: {exc}") from exc
        try:
            data: Any = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ProfileStorageError(
                f"{path} is not valid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})"
            ) from exc
        try:
            return Profile.from_dict(data)
        except ProfileValidationError as exc:
            raise ProfileStorageError(
                f"{path} is not a valid profile: " + "; ".join(exc.errors)
            ) from exc

    def load_all(self) -> list[Profile]:
        """Load every stored profile in slug order. Raises on the first invalid file."""
        return [self.load(slug) for slug in self.list_profiles()]

    def backup(self, name: str, *, timestamp: str | None = None) -> Path | None:
        """Create a timestamped backup of an existing profile file, if present."""
        path = self.path_for(name)
        if not path.is_file():
            return None
        return self._create_backup(path, timestamp=timestamp)

    def save(
        self,
        profile: Profile,
        *,
        overwrite: bool = True,
        timestamp: str | None = None,
    ) -> Path:
        """Validate and atomically save ``profile``; returns the file path.

        If a profile with the same slug already exists, a timestamped backup is
        created first. With ``overwrite=False`` an existing profile is left
        untouched and :class:`ProfileExistsError` is raised. Invalid profiles
        are rejected before any file or backup is touched.
        """
        if not isinstance(profile, Profile):
            raise ProfileStorageError("save() expects a Profile instance")
        try:
            payload = profile.to_dict()  # validates schema and model reference
        except ProfileValidationError as exc:
            raise ProfileStorageError("invalid profile: " + "; ".join(exc.errors)) from exc

        slug = slugify_profile_name(profile.name)
        self._ensure_dirs()
        path = self.profiles_dir / f"{slug}{PROFILE_SUFFIX}"

        if path.exists():
            if not overwrite:
                raise ProfileExistsError(f"profile {slug!r} already exists")
            self._create_backup(path, timestamp=timestamp)

        text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        try:
            self._atomic_write(path, text, mode=0o600)
        except OSError as exc:
            raise ProfileStorageError(f"failed to write profile {path}: {exc}") from exc
        return path

    def delete(self, name: str, *, timestamp: str | None = None) -> Path | None:
        """Remove a profile after moving it to a timestamped backup.

        Returns the backup path, or ``None`` when the profile does not exist.
        """
        path = self.path_for(name)
        if not path.exists():
            return None
        backup_path = self._create_backup(path, timestamp=timestamp)
        try:
            path.unlink()
        except OSError as exc:
            raise ProfileStorageError(f"failed to delete profile {path}: {exc}") from exc
        return backup_path


# ---------------------------------------------------------------------------
# Sanitized export / import
# ---------------------------------------------------------------------------


_SENSITIVE_HEADER_NAMES = frozenset(
    {"authorization", "proxy-authorization", "x-api-key", "api-key", "x-auth-token"}
)


def sanitize_profile(
    profile: Profile, *, placeholder: str = API_KEY_PLACEHOLDER
) -> dict[str, Any]:
    """Return the profile dict with every API key replaced by ``<API_KEY>``.

    Header values containing the provider's API key are redacted too, and
    common auth headers (``Authorization``, ``X-API-Key``, ...) always have
    their token replaced while keeping a ``Bearer``/``Basic`` scheme prefix.
    Raises :class:`ProfileValidationError` if ``profile`` itself is invalid.
    """
    payload = profile.to_dict()
    for provider in payload["providers"].values():
        settings = provider.get("settings")
        key = ""
        if isinstance(settings, dict):
            raw_key = settings.get("apiKey", "")
            key = raw_key if isinstance(raw_key, str) else ""
            settings["apiKey"] = placeholder
        headers = provider.get("headers")
        if isinstance(headers, dict):
            for name, value in list(headers.items()):
                if not isinstance(value, str):
                    continue
                updated = value.replace(key, placeholder) if key else value
                if (
                    isinstance(name, str)
                    and name.lower() in _SENSITIVE_HEADER_NAMES
                    and placeholder not in updated
                ):
                    scheme, sep, _rest = updated.partition(" ")
                    if sep and scheme.lower() in ("bearer", "basic", "token"):
                        updated = f"{scheme} {placeholder}"
                    else:
                        updated = placeholder
                headers[name] = updated
    return payload


def sanitize_profile_json(profile: Profile, *, placeholder: str = API_KEY_PLACEHOLDER) -> str:
    """Serialize a profile to pretty JSON with API keys replaced by ``<API_KEY>``."""
    return (
        json.dumps(sanitize_profile(profile, placeholder=placeholder), indent=2, ensure_ascii=False)
        + "\n"
    )


def export_sanitized_profile(
    profile: Profile,
    path: str | Path,
    *,
    placeholder: str = API_KEY_PLACEHOLDER,
) -> Path:
    """Atomically write a sanitized profile JSON file (``0600``) and return its path."""
    payload = sanitize_profile_json(profile, placeholder=placeholder)
    target = Path(path).expanduser()
    atomic_write_text(target, payload, mode=0o600)
    return target


def exported_placeholder_providers(
    data: Any, *, placeholder: str = API_KEY_PLACEHOLDER
) -> list[str]:
    """Return provider IDs in a sanitized profile payload that need an API key."""
    if isinstance(data, (str, bytes)):
        try:
            data = json.loads(data)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return []
    if not isinstance(data, Mapping):
        return []
    providers = data.get("providers")
    if not isinstance(providers, Mapping):
        return []
    pending: list[str] = []
    for provider_id, entry in providers.items():
        if not isinstance(entry, Mapping):
            continue
        needs_key = False
        settings = entry.get("settings")
        if not isinstance(settings, Mapping):
            needs_key = True
        else:
            key = settings.get("apiKey")
            if not isinstance(key, str) or not key.strip() or key.strip() == placeholder:
                needs_key = True
        headers = entry.get("headers")
        if isinstance(headers, Mapping) and any(
            isinstance(value, str) and placeholder in value for value in headers.values()
        ):
            needs_key = True
        if needs_key:
            pending.append(str(provider_id))
    return pending


def import_profile(
    source: Mapping[str, Any] | str | bytes,
    *,
    api_keys: Mapping[str, str] | None = None,
    name: str | None = None,
    placeholder: str = API_KEY_PLACEHOLDER,
    allow_placeholders: bool = False,
) -> Profile:
    """Parse and validate an imported profile, filling sanitized API keys.

    ``source`` may be a decoded dict or raw JSON text. Providers whose
    ``settings.apiKey`` is ``<API_KEY>`` (or empty) take their key from
    ``api_keys[provider_id]``; ``<API_KEY>`` placeholders inside header values
    are replaced with the same key. Missing keys raise
    :class:`ProfileStorageError` unless ``allow_placeholders=True``.
    """
    if isinstance(source, (str, bytes)):
        try:
            data: Any = json.loads(source)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ProfileStorageError(
                f"imported file is not valid JSON: {getattr(exc, 'msg', str(exc))}"
            ) from exc
    else:
        data = copy.deepcopy(source)

    if not isinstance(data, dict):
        raise ProfileStorageError(
            "imported profile must be a JSON object at the top level"
        )
    if name is not None:
        data["name"] = name

    keys = {str(k): str(v).strip() for k, v in (api_keys or {}).items() if v is not None}
    pending: list[str] = []
    providers = data.get("providers")
    if isinstance(providers, dict):
        for provider_id, entry in providers.items():
            if not isinstance(entry, dict):
                continue
            settings = entry.get("settings")
            if not isinstance(settings, dict):
                settings = {}
                entry["settings"] = settings
            raw_key = settings.get("apiKey")
            key_value = raw_key.strip() if isinstance(raw_key, str) else ""
            needs_key = key_value in ("", placeholder)
            headers = entry.get("headers")
            if isinstance(headers, dict) and any(
                isinstance(value, str) and placeholder in value for value in headers.values()
            ):
                needs_key = True
            if not needs_key:
                continue
            replacement = keys.get(str(provider_id), "")
            if not replacement and key_value and key_value != placeholder:
                replacement = key_value
            if replacement:
                settings["apiKey"] = replacement
                if isinstance(headers, dict):
                    for header_name, header_value in list(headers.items()):
                        if isinstance(header_value, str):
                            headers[header_name] = header_value.replace(placeholder, replacement)
            elif allow_placeholders:
                settings["apiKey"] = placeholder
                pending.append(str(provider_id))
            else:
                pending.append(str(provider_id))

    if pending and not allow_placeholders:
        raise ProfileStorageError(
            "missing API key for provider(s): " + ", ".join(pending)
            + " (sanitized exports use the <API_KEY> placeholder)"
        )

    try:
        return Profile.from_dict(data)
    except ProfileValidationError as exc:
        raise ProfileStorageError("invalid profile: " + "; ".join(exc.errors)) from exc


def import_profile_file(
    path: str | Path,
    *,
    api_keys: Mapping[str, str] | None = None,
    name: str | None = None,
    placeholder: str = API_KEY_PLACEHOLDER,
    allow_placeholders: bool = False,
) -> Profile:
    """Read and import a profile JSON file; see :func:`import_profile`."""
    file_path = Path(path).expanduser()
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ProfileStorageError(f"cannot read profile file {file_path}: {exc}") from exc
    return import_profile(
        text,
        api_keys=api_keys,
        name=name,
        placeholder=placeholder,
        allow_placeholders=allow_placeholders,
    )
