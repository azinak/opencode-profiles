"""Desktop GUI for opencode-profiles.

The interface is built with ``customtkinter`` when it is installed and falls
back to a clean dark ``tkinter``/``ttk`` theme otherwise. Tkinter is imported
lazily inside :func:`launch` so that importing this module (and therefore
``python3 -m opencode_profiles``) works on Python builds without Tk.

Every blocking operation -- model discovery, streaming probes, saving/applying
the config and ``opencode reload`` -- runs on a worker thread. Workers never
touch Tk widgets: they push callbacks onto a queue that the UI thread drains
with ``after()``.
"""

from __future__ import annotations

import copy
import json
import queue
import re
import subprocess
import sys
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .config_io import (
    ApplyPlan,
    ApplyResult,
    ConfigError,
    ConfigReadError,
    LegacyProvider,
    apply_plan,
    atomic_write_text,
    create_backup,
    detect_legacy_providers,
    format_config,
    global_config_path,
    migrate_legacy_providers,
    plan_apply,
    plan_legacy_migration,
    project_config_path,
    read_config,
    unified_diff,
)
from .models import (
    PACKAGE_ANTHROPIC,
    PACKAGE_OPENAI_COMPATIBLE,
    PACKAGE_OPENAI_RESPONSES,
    ModelConfig,
    Profile,
    ProfileValidationError,
    ProviderConfig,
)
from .storage import (
    API_KEY_PLACEHOLDER,
    ProfileStore,
    ProfileStorageError,
    export_sanitized_profile,
    exported_placeholder_providers,
    import_profile,
    slugify_profile_name,
)

__all__ = [
    "GuiUnavailableError",
    "BackupInfo",
    "RestoreResult",
    "detect_opencode_version",
    "list_backups",
    "latest_backup",
    "restore_backup",
    "restore_latest_backup",
    "mask_diff",
    "format_probe_badge",
    "package_label",
    "package_from_label",
    "launch",
    "main",
]

APP_TITLE = "OpenCode Profiles"
DEFAULT_OUTPUT_LIMIT = 16384
DISCOVERY_TIMEOUT = 15.0
PROBE_TIMEOUT = 15.0
RELOAD_TIMEOUT = 30.0
MAX_VISIBLE_MODELS = 300
EVENT_POLL_MS = 40
MAX_RECENT_BACKUPS = 30

NO_DEFAULT_LABEL = "Select default model…"
NEW_PROVIDER_LABEL = "＋ New provider…"
ALLOWED_PACKAGES: tuple[tuple[str, str], ...] = (
    ("openai-compatible", PACKAGE_OPENAI_COMPATIBLE),
    ("openai/responses", PACKAGE_OPENAI_RESPONSES),
    ("anthropic", PACKAGE_ANTHROPIC),
)
PACKAGE_LABELS: dict[str, str] = {pkg: label for label, pkg in ALLOWED_PACKAGES}
LABEL_PACKAGES: dict[str, str] = {label: pkg for label, pkg in ALLOWED_PACKAGES}

STATUS_LABELS: dict[str, str] = {
    "ok": "OK",
    "empty_stream": "Empty Stream",
    "401_unauthorized_client": "401",
    "402_payment_required": "402",
    "503_no_channel": "503",
    "timeout": "Timeout",
    "error": "Error",
}


class GuiUnavailableError(RuntimeError):
    """Raised when the GUI cannot start (missing Tk/Tk library or display)."""


# ---------------------------------------------------------------------------
# Pure helpers (safe to import and test without Tk)
# ---------------------------------------------------------------------------


def detect_opencode_version(
    executable: str = "opencode", *, timeout: float = 2.0
) -> str | None:
    """Return the installed OpenCode version (e.g. ``"2.5.1"``) or ``None``."""
    try:
        completed = subprocess.run(
            [str(executable), "--version"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = f"{completed.stdout or ''}\n{completed.stderr or ''}"
    match = re.search(r"\bv?(\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?)", output)
    if not match:
        return None
    return match.group(1)


def package_label(package: str | None) -> str:
    """Human label for a package string; unknown values are returned verbatim."""
    if not package:
        return ""
    return PACKAGE_LABELS.get(package, package)


def package_from_label(label: str | None) -> str | None:
    """Resolve a dropdown label (or an already-full package string)."""
    if not label:
        return None
    if label in LABEL_PACKAGES:
        return LABEL_PACKAGES[label]
    if label in PACKAGE_LABELS:
        return label
    return None


def _mask_secret(secret: str | None) -> str:
    """Same rule as ``discovery.mask_secret``: ``prefix...last4`` or ``***``."""
    if not isinstance(secret, str) or len(secret) < 12:
        return "***"
    return f"{secret[:4]}...{secret[-4:]}"


_APIKEY_RE = re.compile(r'("apiKey"\s*:\s*")([^"]*)(")')


def mask_diff(diff: str, secrets: Iterable[str | None] = ()) -> str:
    """Return ``diff`` with API keys masked for safe display in the preview.

    Masks every JSON ``"apiKey"`` value (keeping the ``prefix...last4`` hint
    when the value is long enough) and replaces any explicitly supplied secret
    strings, including ones that appear outside an ``apiKey`` field.
    """
    if not diff:
        return diff
    masked = _APIKEY_RE.sub(lambda m: f"{m.group(1)}{_mask_secret(m.group(2))}{m.group(3)}", diff)
    for secret in secrets:
        if isinstance(secret, str) and len(secret) >= 4 and secret in masked:
            masked = masked.replace(secret, _mask_secret(secret))
    return masked


def probe_status_label(status: str | None) -> str:
    if not status:
        return "Error"
    return STATUS_LABELS.get(status, status)


def format_probe_badge(report: Any) -> tuple[str, str]:
    """Render a :class:`ModelProbeReport` as ``(text, tone)`` for a row badge.

    ``tone`` is one of ``ok``, ``warn``, ``error``, ``muted``. Working models
    show ``OK · <ttft> ms · <package>``; failures list the distinct protocol
    statuses, e.g. ``Empty Stream / 401``.
    """
    recommended = getattr(report, "recommended", None)
    if recommended is not None:
        parts = ["OK"]
        if recommended.ttft_ms is not None:
            parts.append(f"{recommended.ttft_ms:.0f} ms")
        if recommended.package:
            parts.append(package_label(recommended.package))
        return " · ".join(parts), "ok"

    results = list(getattr(report, "results", {}).values())
    labels: list[str] = []
    for result in results:
        label = probe_status_label(result.status)
        if label not in labels:
            labels.append(label)
    if not labels:
        return "Not probed", "muted"
    statuses = {r.status for r in results}
    tone = "warn" if statuses <= {"empty_stream", "timeout"} else "error"
    return " / ".join(labels), tone


def _format_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


@dataclass(frozen=True)
class BackupInfo:
    """One backup file found next to a target ``opencode.json``."""

    path: Path
    size: int
    modified: float

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def modified_text(self) -> str:
        return datetime.fromtimestamp(self.modified).strftime("%Y-%m-%d %H:%M:%S")

    @property
    def meta_text(self) -> str:
        return f"{_format_size(self.size)} · {self.modified_text}"


@dataclass(frozen=True)
class RestoreResult:
    """Outcome of :func:`restore_backup`."""

    target: Path
    restored_from: Path
    changed: bool
    safety_backup: Path | None = None


def list_backups(target: str | Path, *, limit: int | None = None) -> list[BackupInfo]:
    """List ``<target>.bak*`` backups next to ``target``, newest first."""
    target = Path(target).expanduser()
    parent = target.parent
    if not parent.is_dir():
        return []
    prefix = f"{target.name}.bak"
    backups: list[BackupInfo] = []
    try:
        entries = list(parent.iterdir())
    except OSError:
        return []
    for entry in entries:
        try:
            if not entry.is_file() or not entry.name.startswith(prefix):
                continue
            st = entry.stat()
        except OSError:
            continue
        backups.append(BackupInfo(path=entry, size=st.st_size, modified=st.st_mtime))
    backups.sort(key=lambda item: (item.modified, item.name), reverse=True)
    if limit is not None:
        backups = backups[: max(0, limit)]
    return backups


def latest_backup(target: str | Path) -> BackupInfo | None:
    """Return the newest backup next to ``target``, or ``None`` when there is none."""
    backups = list_backups(target, limit=1)
    return backups[0] if backups else None


def restore_latest_backup(target: str | Path) -> RestoreResult | None:
    """Restore the newest backup for ``target``; ``None`` when no backup exists."""
    backup = latest_backup(target)
    if backup is None:
        return None
    return restore_backup(target, backup.path)


def restore_backup(target: str | Path, backup: str | Path) -> RestoreResult:
    """Restore ``backup`` over ``target`` safely.

    The backup must be a readable JSON object. When the current target differs
    it is first copied to a fresh timestamped safety backup; the restore itself
    is an atomic ``0600`` write. Raises :class:`ConfigError` on bad input.
    """
    target = Path(target).expanduser()
    backup = Path(backup).expanduser()
    try:
        backup_text = backup.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read backup {backup}: {exc}") from exc
    try:
        data = json.loads(backup_text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"backup {backup} is not valid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"backup {backup} is not an OpenCode config (expected a JSON object)")

    current_text: str | None
    try:
        current_text = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        current_text = None
    except OSError as exc:
        raise ConfigError(f"cannot read current config {target}: {exc}") from exc

    if current_text == backup_text:
        return RestoreResult(target=target, restored_from=backup, changed=False)

    safety: Path | None = None
    if current_text is not None:
        safety = create_backup(target)
    atomic_write_text(target, backup_text, mode=0o600)
    return RestoreResult(target=target, restored_from=backup, changed=True, safety_backup=safety)


# ---------------------------------------------------------------------------
# Tk / CustomTkinter widget layer
# ---------------------------------------------------------------------------

COLORS: dict[str, str] = {
    "bg": "#0b1220",
    "panel": "#111a2e",
    "panel2": "#18243d",
    "input": "#0d1628",
    "border": "#2a3a57",
    "text": "#e6edf7",
    "muted": "#93a4bf",
    "accent": "#3b82f6",
    "accent_hover": "#2563eb",
    "danger": "#dc2626",
    "danger_hover": "#b91c1c",
    "danger_soft": "#7f1d1d",
    "ok": "#22c55e",
    "warn": "#f59e0b",
    "success_btn": "#15803d",
    "success_hover": "#166534",
    "white": "#ffffff",
}

_FONT = "DejaVu Sans"
_MONO = "DejaVu Sans Mono"

_TK: Any = None
_CTK: Any = None
_USE_CTK = False


def _init_toolkit(tk_mod: Any, ctk_mod: Any) -> None:
    """Record which toolkit widgets should use (called from ``launch``)."""
    global _TK, _CTK, _USE_CTK
    _TK, _CTK = tk_mod, ctk_mod
    _USE_CTK = ctk_mod is not None
    if _USE_CTK:
        _CTK.set_appearance_mode("dark")
    else:
        style = tk_mod.ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Dark.TCombobox",
            fieldbackground=COLORS["input"],
            background=COLORS["panel2"],
            foreground=COLORS["text"],
            arrowcolor=COLORS["text"],
            bordercolor=COLORS["border"],
            lightcolor=COLORS["panel2"],
            darkcolor=COLORS["panel2"],
            selectbackground=COLORS["input"],
            selectforeground=COLORS["text"],
            padding=4,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", COLORS["input"])],
            foreground=[("readonly", COLORS["text"])],
            selectbackground=[("readonly", COLORS["input"])],
            selectforeground=[("readonly", COLORS["text"])],
            bordercolor=[("focus", COLORS["accent"])],
        )
        style.configure(
            "Dark.Vertical.TScrollbar",
            troughcolor=COLORS["panel"],
            background=COLORS["border"],
            bordercolor=COLORS["panel"],
            arrowcolor=COLORS["muted"],
            darkcolor=COLORS["border"],
            lightcolor=COLORS["border"],
        )


_LABEL_STYLES: dict[str, tuple[str, int, str, bool]] = {
    # style: (color key, font size, weight, mono)
    "title": ("text", 21, "bold", False),
    "heading": ("text", 15, "bold", False),
    "subheading": ("text", 13, "bold", False),
    "section": ("muted", 10, "bold", False),
    "body": ("text", 12, "normal", False),
    "muted": ("muted", 11, "normal", False),
    "small": ("muted", 10, "normal", False),
    "path": ("muted", 10, "normal", True),
    "badge_ok": ("ok", 11, "bold", False),
    "badge_warn": ("warn", 11, "bold", False),
    "badge_error": ("danger", 11, "bold", False),
    "badge_muted": ("muted", 11, "normal", False),
    "status_info": ("muted", 12, "normal", False),
    "status_ok": ("ok", 12, "bold", False),
    "status_warn": ("warn", 12, "bold", False),
    "status_error": ("danger", 12, "bold", False),
}

_BUTTON_STYLES: dict[str, tuple[str, str, str]] = {
    # style: (background, hover/active, foreground)
    "primary": (COLORS["accent"], COLORS["accent_hover"], COLORS["white"]),
    "success": (COLORS["success_btn"], COLORS["success_hover"], COLORS["white"]),
    "secondary": (COLORS["panel2"], COLORS["border"], COLORS["text"]),
    "danger": (COLORS["danger"], COLORS["danger_hover"], COLORS["white"]),
    "ghost": (COLORS["panel"], COLORS["panel2"], COLORS["muted"]),
}


class _Widget:
    """Common proxy: geometry/config calls go straight to the real widget."""

    _w: Any
    _bg: str

    def __getattr__(self, name: str) -> Any:
        return getattr(self._w, name)

    def destroy(self) -> None:
        try:
            self._w.destroy()
        except Exception:
            pass


class Frame(_Widget):
    def __init__(
        self,
        master: Any,
        *,
        fg: str | None = None,
        border: bool = False,
        height: int | None = None,
    ):
        bg = fg or COLORS["panel"]
        parent = master._w if master is not None else None
        if _USE_CTK:
            kwargs: dict[str, Any] = {"fg_color": bg, "corner_radius": 10}
            if border:
                kwargs.update(border_width=1, border_color=COLORS["border"])
            if height is not None:
                kwargs["height"] = height
            widget = _CTK.CTkFrame(parent, **kwargs)
        else:
            kwargs = {
                "bg": bg,
                "bd": 0,
                "highlightthickness": 1 if border else 0,
                "highlightbackground": COLORS["border"],
            }
            if height is not None:
                kwargs["height"] = height
            widget = _TK.Frame(parent, **kwargs)
        self._w = widget
        self._bg = bg


class Label(_Widget):
    def __init__(
        self,
        master: Any,
        text: str = "",
        *,
        style: str = "body",
        anchor: str = "w",
        justify: str = "left",
        wraplength: int = 0,
    ):
        self._style = style
        parent = master._w if master is not None else None
        self._bg = getattr(master, "_bg", COLORS["bg"])
        if _USE_CTK:
            color, size, weight, mono = _LABEL_STYLES[style]
            widget = _CTK.CTkLabel(
                parent,
                text=text,
                text_color=COLORS[color],
                font=(_MONO if mono else _FONT, size, weight),
                anchor=anchor,
                justify=justify,
                wraplength=wraplength or 0,
            )
        else:
            color, size, weight, mono = _LABEL_STYLES[style]
            widget = _TK.Label(
                parent,
                text=text,
                fg=COLORS[color],
                bg=self._bg,
                font=(_MONO if mono else _FONT, size, weight),
                anchor=anchor,
                justify=justify,
                wraplength=wraplength or 0,
            )
        self._w = widget

    def set_text(self, text: str) -> None:
        self._w.configure(text=text)

    def set_style(self, style: str) -> None:
        self._style = style
        color, size, weight, mono = _LABEL_STYLES[style]
        if _USE_CTK:
            self._w.configure(text_color=COLORS[color], font=(_MONO if mono else _FONT, size, weight))
        else:
            self._w.configure(fg=COLORS[color], font=(_MONO if mono else _FONT, size, weight))


class Button(_Widget):
    def __init__(
        self,
        master: Any,
        text: str,
        command: Callable[[], Any] | None = None,
        *,
        style: str = "secondary",
        small: bool = False,
        width: int | None = None,
        state: str = "normal",
    ):
        self._bg = getattr(master, "_bg", COLORS["bg"])
        parent = master._w
        bg, hover, fg = _BUTTON_STYLES[style]
        if style == "ghost" and not _USE_CTK:
            bg = self._bg
        self._style = style
        self._small = small
        if _USE_CTK:
            widget = _CTK.CTkButton(
                parent,
                text=text,
                command=command or (lambda: None),
                fg_color=bg if style != "ghost" else "transparent",
                hover_color=hover,
                text_color=fg if style != "ghost" else COLORS["muted"],
                text_color_disabled=COLORS["muted"],
                corner_radius=6,
                border_width=0,
                height=24 if small else 32,
                width=width if width is not None else (0 if small else 110),
                font=(_FONT, 10 if small else 12, "bold" if style != "ghost" else "normal"),
                state=state,
            )
        else:
            widget = _TK.Button(
                parent,
                text=text,
                command=command,
                bg=bg,
                fg=fg if style != "ghost" else COLORS["muted"],
                activebackground=hover,
                activeforeground=COLORS["text"],
                disabledforeground=COLORS["muted"],
                relief="flat",
                bd=0,
                highlightthickness=0,
                padx=6 if small else 12,
                pady=2 if small else 5,
                cursor="hand2",
                font=(_FONT, 10 if small else 11, "bold" if style != "ghost" else "normal"),
                width=width if width is not None else (0 if small else 12),
                state=state,
            )
        self._w = widget

    def set_text(self, text: str) -> None:
        self._w.configure(text=text)

    def set_state(self, state: str) -> None:
        self._w.configure(state=state)

    def set_style(self, style: str) -> None:
        self._style = style
        bg, hover, fg = _BUTTON_STYLES[style]
        if _USE_CTK:
            self._w.configure(
                fg_color=bg if style != "ghost" else "transparent",
                hover_color=hover,
                text_color=fg if style != "ghost" else COLORS["muted"],
            )
        else:
            if style == "ghost":
                bg = self._bg
            self._w.configure(bg=bg, fg=fg if style != "ghost" else COLORS["muted"], activebackground=hover)


class Entry(_Widget):
    def __init__(
        self,
        master: Any,
        *,
        textvariable: Any = None,
        placeholder: str = "",
        show: str | None = None,
        width: int | None = None,
        state: str = "normal",
    ):
        self._bg = getattr(master, "_bg", COLORS["bg"])
        parent = master._w
        if _USE_CTK:
            kwargs: dict[str, Any] = {
                "textvariable": textvariable,
                "placeholder_text": placeholder or "",
                "height": 32,
                "fg_color": COLORS["input"],
                "border_color": COLORS["border"],
                "border_width": 1,
                "text_color": COLORS["text"],
                "placeholder_text_color": COLORS["muted"],
                "font": (_FONT, 12),
                "state": state,
            }
            if width is not None:
                kwargs["width"] = width
            if show:
                kwargs["show"] = show
            widget = _CTK.CTkEntry(parent, **kwargs)
        else:
            kwargs = {
                "textvariable": textvariable,
                "bg": COLORS["input"],
                "fg": COLORS["text"],
                "insertbackground": COLORS["text"],
                "relief": "flat",
                "highlightthickness": 1,
                "highlightbackground": COLORS["border"],
                "highlightcolor": COLORS["accent"],
                "font": (_FONT, 11),
                "state": state,
            }
            if width is not None:
                kwargs["width"] = width
            if show:
                kwargs["show"] = show
            widget = _TK.Entry(parent, **kwargs)
        self._w = widget

    def get(self) -> str:
        return self._w.get()

    def set(self, value: str) -> None:
        state = str(self._w.cget("state"))
        if state == "disabled":
            return
        try:
            self._w.delete(0, "end")
            self._w.insert(0, value)
        except Exception:
            pass

    def set_show(self, visible: bool) -> None:
        self._w.configure(show="" if visible else "*")

    def set_state(self, state: str) -> None:
        self._w.configure(state=state)


class ComboBox(_Widget):
    def __init__(
        self,
        master: Any,
        *,
        values: Sequence[str] = (),
        textvariable: Any = None,
        command: Callable[[str], Any] | None = None,
        width: int | None = None,
    ):
        self._bg = getattr(master, "_bg", COLORS["bg"])
        self._command = command
        self._variable = textvariable
        parent = master._w
        clean_values = [str(v) for v in values] or [""]
        if _USE_CTK:
            kwargs: dict[str, Any] = {
                "values": clean_values,
                "variable": textvariable,
                "command": command or (lambda _value: None),
                "state": "readonly",
                "height": 32,
                "fg_color": COLORS["input"],
                "border_color": COLORS["border"],
                "border_width": 1,
                "button_color": COLORS["border"],
                "button_hover_color": COLORS["accent"],
                "dropdown_fg_color": COLORS["panel2"],
                "dropdown_hover_color": COLORS["border"],
                "dropdown_text_color": COLORS["text"],
                "text_color": COLORS["text"],
                "font": (_FONT, 12),
            }
            if width is not None:
                kwargs["width"] = width
            widget = _CTK.CTkComboBox(parent, **kwargs)
        else:
            widget = _TK.ttk.Combobox(
                parent,
                values=clean_values,
                textvariable=textvariable,
                state="readonly",
                style="Dark.TCombobox",
                font=(_FONT, 10),
                width=width // 8 if width else 24,
            )
            if command is not None and textvariable is not None:
                widget.bind("<<ComboboxSelected>>", lambda _event: command(textvariable.get()))
        self._w = widget

    def set_values(self, values: Sequence[str]) -> None:
        clean = [str(v) for v in values] or [""]
        if _USE_CTK:
            self._w.configure(values=clean)
        else:
            self._w.configure(values=clean)

    def set_command(self, command: Callable[[str], Any] | None) -> None:
        self._command = command
        if _USE_CTK:
            self._w.configure(command=command or (lambda _value: None))
        elif command is not None and self._variable is not None:
            self._w.bind("<<ComboboxSelected>>", lambda _event: command(self._variable.get()))

    def set(self, value: str) -> None:
        if _USE_CTK:
            self._w.set(value)
        elif self._variable is not None:
            self._variable.set(value)
            self._w.set(value)

    def get(self) -> str:
        return self._w.get()

    def set_state(self, state: str) -> None:
        if _USE_CTK:
            self._w.configure(state=state)
        else:
            self._w.configure(state="readonly" if state == "normal" else state)


class CheckBox(_Widget):
    def __init__(
        self,
        master: Any,
        *,
        text: str,
        variable: Any,
        command: Callable[[], Any] | None = None,
    ):
        self._bg = getattr(master, "_bg", COLORS["bg"])
        parent = master._w
        if _USE_CTK:
            widget = _CTK.CTkCheckBox(
                parent,
                text=text,
                variable=variable,
                command=command or (lambda: None),
                checkbox_width=18,
                checkbox_height=18,
                corner_radius=4,
                border_width=2,
                fg_color=COLORS["accent"],
                hover_color=COLORS["accent_hover"],
                border_color=COLORS["border"],
                text_color=COLORS["text"],
                font=(_FONT, 11),
            )
        else:
            widget = _TK.Checkbutton(
                parent,
                text=text,
                variable=variable,
                command=command,
                bg=self._bg,
                fg=COLORS["text"],
                selectcolor=COLORS["input"],
                activebackground=self._bg,
                activeforeground=COLORS["text"],
                highlightthickness=0,
                bd=0,
                anchor="w",
                font=(_FONT, 10),
            )
        self._w = widget

    def set_state(self, state: str) -> None:
        self._w.configure(state=state)

    def set_text(self, text: str) -> None:
        self._w.configure(text=text)


class RadioButton(_Widget):
    def __init__(
        self,
        master: Any,
        *,
        text: str,
        variable: Any,
        value: str,
        command: Callable[[], Any] | None = None,
    ):
        self._bg = getattr(master, "_bg", COLORS["bg"])
        parent = master._w
        if _USE_CTK:
            widget = _CTK.CTkRadioButton(
                parent,
                text=text,
                variable=variable,
                value=value,
                command=command or (lambda: None),
                radiobutton_width=18,
                radiobutton_height=18,
                fg_color=COLORS["accent"],
                hover_color=COLORS["accent_hover"],
                border_color=COLORS["border"],
                border_width_unchecked=2,
                border_width_checked=4,
                text_color=COLORS["text"],
                font=(_FONT, 11),
            )
        else:
            widget = _TK.Radiobutton(
                parent,
                text=text,
                variable=variable,
                value=value,
                command=command or (lambda: None),
                bg=self._bg,
                fg=COLORS["text"],
                selectcolor=COLORS["input"],
                activebackground=self._bg,
                activeforeground=COLORS["text"],
                highlightthickness=0,
                bd=0,
                anchor="w",
                font=(_FONT, 10),
            )
        self._w = widget


class TextArea(_Widget):
    def __init__(
        self,
        master: Any,
        *,
        height: int = 120,
        readonly: bool = True,
        mono: bool = True,
        wrap: str = "word",
    ):
        self._bg = getattr(master, "_bg", COLORS["bg"])
        self._readonly = readonly
        self._mono = mono
        self._text: Any
        parent = master._w
        if _USE_CTK:
            widget = _CTK.CTkTextbox(
                parent,
                height=height,
                fg_color=COLORS["input"],
                text_color=COLORS["text"],
                font=(_MONO if mono else _FONT, 11),
                corner_radius=6,
                border_width=0,
                wrap=wrap,
                scrollbar_button_color=COLORS["border"],
                scrollbar_button_hover_color=COLORS["muted"],
            )
            self._w = widget
            self._text = widget
        else:
            outer = _TK.Frame(parent, bg=COLORS["input"], highlightthickness=1, highlightbackground=COLORS["border"])
            text = _TK.Text(
                outer,
                height=max(3, height // 20),
                bg=COLORS["input"],
                fg=COLORS["text"],
                insertbackground=COLORS["text"],
                relief="flat",
                bd=0,
                highlightthickness=0,
                wrap=wrap,
                font=(_MONO if mono else _FONT, 10),
                padx=8,
                pady=6,
                state="disabled" if readonly else "normal",
            )
            scroll = _TK.ttk.Scrollbar(outer, orient="vertical", command=text.yview, style="Dark.Vertical.TScrollbar")
            text.configure(yscrollcommand=scroll.set)
            text.grid(row=0, column=0, sticky="nsew")
            scroll.grid(row=0, column=1, sticky="ns")
            outer.grid_rowconfigure(0, weight=1)
            outer.grid_columnconfigure(0, weight=1)
            self._w = outer
            self._text = text

    def set_text(self, text: str) -> None:
        self._text.configure(state="normal")
        self._text.delete("1.0", "end")
        self._text.insert("1.0", text)
        self._text.configure(state="disabled" if self._readonly else "normal")
        if self._readonly:
            try:
                self._text.yview_moveto(0)
            except Exception:
                pass

    def get_text(self) -> str:
        return self._text.get("1.0", "end-1c")


class Scrollable(_Widget):
    """Vertically scrollable container; add children to ``.body``."""

    def __init__(self, master: Any, *, height: int = 160):
        self._bg = COLORS["panel"]
        parent = master._w
        if _USE_CTK:
            widget = _CTK.CTkScrollableFrame(
                parent,
                fg_color=COLORS["panel"],
                corner_radius=8,
                scrollbar_button_color=COLORS["border"],
                scrollbar_button_hover_color=COLORS["muted"],
            )
            self._w = widget
            self.body = self
        else:
            outer = _TK.Frame(parent, bg=COLORS["panel"], height=height)
            outer.grid_propagate(False)
            outer.pack_propagate(False)
            canvas = _TK.Canvas(outer, bg=COLORS["panel"], highlightthickness=0, bd=0, height=height)
            scroll = _TK.ttk.Scrollbar(
                outer, orient="vertical", command=canvas.yview, style="Dark.Vertical.TScrollbar"
            )
            canvas.configure(yscrollcommand=scroll.set)
            canvas.pack(side="left", fill="both", expand=True)
            scroll.pack(side="right", fill="y")
            inner = _TK.Frame(canvas, bg=COLORS["panel"])
            window_id = canvas.create_window((0, 0), window=inner, anchor="nw")
            inner.bind(
                "<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all"))
            )
            canvas.bind(
                "<Configure>", lambda e: canvas.itemconfigure(window_id, width=e.width)
            )

            def on_wheel(event: Any) -> None:
                delta = 0
                if getattr(event, "num", None) == 4:
                    delta = -1
                elif getattr(event, "num", None) == 5:
                    delta = 1
                elif getattr(event, "delta", 0):
                    delta = -1 if event.delta > 0 else 1
                if delta:
                    canvas.yview_scroll(delta * 3, "units")

            def enter(_event: Any) -> None:
                canvas.bind_all("<MouseWheel>", on_wheel)
                canvas.bind_all("<Button-4>", on_wheel)
                canvas.bind_all("<Button-5>", on_wheel)

            def leave(_event: Any) -> None:
                canvas.unbind_all("<MouseWheel>")
                canvas.unbind_all("<Button-4>")
                canvas.unbind_all("<Button-5>")

            outer.bind("<Enter>", enter)
            outer.bind("<Leave>", leave)
            self._w = outer
            self._canvas = canvas
            self.body = Frame.__new__(Frame)
            self.body._w = inner
            self.body._bg = COLORS["panel"]

    def scroll_to_top(self) -> None:
        if _USE_CTK:
            try:
                self._w._parent_canvas.yview_moveto(0)
            except Exception:
                pass
        else:
            try:
                self._canvas.yview_moveto(0)
            except Exception:
                pass


def _separator(master: Any) -> Frame:
    if _USE_CTK:
        sep = Frame(master, fg=COLORS["border"])
        sep._w.configure(height=1, corner_radius=0)
        return sep
    sep = Frame(master, fg=COLORS["border"], height=1)
    return sep


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------


@dataclass
class _ProfileOption:
    label: str
    slug: str | None
    profile: Profile | None
    error: str | None = None


def _lazy_discovery() -> Any:
    """Import discovery on demand so importing gui never requires httpx/Tk."""
    from . import discovery

    return discovery


class App:
    """Main application window."""

    def __init__(
        self,
        root: Any,
        *,
        store: ProfileStore | None = None,
        opencode_version: str | None = None,
        detect_version: bool = True,
    ):
        self.root = root
        self._w = root
        self._bg = COLORS["bg"]
        self.store = store if store is not None else ProfileStore()
        if opencode_version is not None:
            self.opencode_version = opencode_version
        elif detect_version:
            self.opencode_version = detect_opencode_version()
        else:
            self.opencode_version = None

        self._events: queue.Queue[Callable[[], Any]] = queue.Queue()
        self._closed = False
        self._busy = 0
        self._suppress = False
        self._form_epoch = 0

        self.profile: Profile | None = None
        self.loaded_slug: str | None = None
        self._current_profile_label: str | None = None
        self._profile_options: dict[str, _ProfileOption] = {}
        self._profile_dirty = False

        self._current_provider_label: str = NEW_PROVIDER_LABEL
        self._draft_original_pid: str | None = None
        self._draft_models: dict[str, ModelConfig] = {}
        self._fetched_models: list[str] = []
        self._probe_reports: dict[str, Any] = {}
        self._pending_default_ref: str | None = None
        self._provider_dirty = False
        self._default_dirty = False
        self._editing_model: str | None = None
        self._candidate_ids: list[str] = []
        self._rows: dict[str, dict[str, Any]] = {}
        self._empty_label: Label | None = None
        self._search_job: str | None = None
        self._header_rows: list[dict[str, Any]] = []
        self._last_dir: str | None = None
        self._status_job: str | None = None
        self._status_text = "Ready."
        self._action_buttons: list[Button] = []
        self._ui_ready = False
        self._legacy_candidates: list[LegacyProvider] = []
        self._legacy_target: Path | None = None
        self._legacy_dismissed_for: str | None = None
        self._corrupt_warned: set[str] = set()
        self._target_check_job: str | None = None

        self._build_vars()
        self._configure_root()
        self._build_ui()
        self._init_profiles()
        self._ui_ready = True
        self._refresh_legacy_banner()
        self.root.after(EVENT_POLL_MS, self._drain_events)
        self.root.after(180, self._startup_target_check)

    # -- variables -----------------------------------------------------------

    def _var_str(self, value: str = "") -> Any:
        return _TK.StringVar(master=self.root, value=value)

    def _var_bool(self, value: bool = False) -> Any:
        return _TK.BooleanVar(master=self.root, value=value)

    def _build_vars(self) -> None:
        self.profile_var = self._var_str("")
        self.scope_var = self._var_str("global")
        self.project_dir_var = self._var_str("")
        self.provider_select_var = self._var_str(NEW_PROVIDER_LABEL)
        self.pid_var = self._var_str("")
        self.name_var = self._var_str("")
        self.base_url_var = self._var_str("")
        self.api_key_var = self._var_str("")
        self.package_var = self._var_str(ALLOWED_PACKAGES[0][0])
        self.show_key_var = self._var_bool(False)
        self.search_var = self._var_str("")
        self.default_model_var = self._var_str(NO_DEFAULT_LABEL)
        self.edit_name_var = self._var_str("")
        self.edit_limit_var = self._var_str("")
        self.reload_var = self._var_bool(True)

        self.pid_var.trace_add("write", lambda *_: self._on_field_change("pid"))
        self.name_var.trace_add("write", lambda *_: self._on_field_change("name"))
        self.base_url_var.trace_add("write", lambda *_: self._on_field_change("base_url"))
        self.api_key_var.trace_add("write", lambda *_: self._on_field_change("api_key"))
        self.package_var.trace_add("write", lambda *_: self._on_field_change("package"))
        self.search_var.trace_add("write", lambda *_: self._on_search_changed())
        self.project_dir_var.trace_add("write", lambda *_: self._on_target_change())

    def _configure_root(self) -> None:
        self.root.title(APP_TITLE)
        width, height = 1300, 880
        try:
            screen_w = self.root.winfo_screenwidth()
            screen_h = self.root.winfo_screenheight()
            x = max(0, (screen_w - width) // 2)
            y = max(0, (screen_h - height) // 2)
        except Exception:
            x, y = 0, 0
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        try:
            self.root.minsize(1080, 740)
        except Exception:
            pass
        if _USE_CTK:
            self.root.configure(fg_color=COLORS["bg"])
        else:
            self.root.configure(bg=COLORS["bg"])
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(0, weight=1)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # -- layout --------------------------------------------------------------

    def _build_ui(self) -> None:
        container = Frame(self, fg=COLORS["bg"])
        container.grid(row=0, column=0, sticky="nsew")
        container.grid_columnconfigure(0, weight=0, minsize=300)
        container.grid_columnconfigure(1, weight=1)
        container.grid_rowconfigure(0, weight=1)

        sidebar = Frame(container, fg=COLORS["panel"], border=True)
        sidebar.grid(row=0, column=0, sticky="nsew", padx=(14, 7), pady=(14, 7))
        sidebar.grid_columnconfigure(0, weight=1)
        self._build_sidebar(sidebar)

        main = Frame(container, fg=COLORS["bg"])
        main.grid(row=0, column=1, sticky="nsew", padx=(7, 14), pady=(14, 7))
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(2, weight=1)

        self.legacy_banner = Frame(main, fg=COLORS["panel2"], border=True)
        self.legacy_banner.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.legacy_banner.grid_columnconfigure(0, weight=1)
        self.legacy_banner_label = Label(
            self.legacy_banner, "", style="body", wraplength=720
        )
        self.legacy_banner_label.grid(row=0, column=0, sticky="w", padx=14, pady=10)
        self.legacy_review_button = self._button(
            self.legacy_banner,
            "Review Migration…",
            self._on_review_legacy,
            style="primary",
            small=True,
        )
        self.legacy_review_button.grid(row=0, column=1, sticky="e", padx=(8, 4), pady=8)
        self.legacy_dismiss_button = self._button(
            self.legacy_banner,
            "Dismiss",
            self._dismiss_legacy_banner,
            style="ghost",
            small=True,
        )
        self.legacy_dismiss_button.grid(row=0, column=2, sticky="e", padx=(0, 10), pady=8)
        self.legacy_banner.grid_remove()

        provider_panel = Frame(main, border=True)
        provider_panel.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        provider_panel.grid_columnconfigure(0, weight=1)
        self._build_provider_panel(provider_panel)

        models_panel = Frame(main, border=True)
        models_panel.grid(row=2, column=0, sticky="nsew")
        models_panel.grid_columnconfigure(0, weight=1)
        models_panel.grid_rowconfigure(0, weight=1)
        self._build_models_panel(models_panel)

        bottom = Frame(self, fg=COLORS["panel"], border=True)
        bottom.grid(row=1, column=0, sticky="ew", padx=14, pady=(7, 14))
        bottom.grid_columnconfigure(0, weight=1)
        self._build_bottom_bar(bottom)

    def _button(self, parent: Any, text: str, command: Callable[[], Any], *, style: str = "secondary", small: bool = False, action: bool = True) -> Button:
        button = Button(parent, text, command, style=style, small=small)
        if action:
            self._action_buttons.append(button)
        return button

    def _build_sidebar(self, sidebar: Frame) -> None:
        row = 0
        Label(sidebar, "OpenCode Profiles", style="title").grid(
            row=row, column=0, sticky="w", padx=16, pady=(18, 0)
        )
        row += 1
        Label(sidebar, "Profiles · Providers · Models", style="muted").grid(
            row=row, column=0, sticky="w", padx=16, pady=(2, 0)
        )
        row += 1
        _separator(sidebar).grid(row=row, column=0, sticky="ew", padx=16, pady=(14, 12))
        row += 1

        Label(sidebar, "PROFILE", style="section").grid(row=row, column=0, sticky="w", padx=16)
        row += 1
        self.profile_combo = ComboBox(sidebar, values=[], textvariable=self.profile_var)
        self.profile_combo.grid(row=row, column=0, sticky="ew", padx=16, pady=(4, 8))
        self._bind_profile_combo()
        row += 1

        prof_buttons = Frame(sidebar, fg=COLORS["panel"])
        prof_buttons.grid(row=row, column=0, sticky="ew", padx=14, pady=(0, 6))
        for index in range(3):
            prof_buttons.grid_columnconfigure(index, weight=1, uniform="pbtn")
        self._button(prof_buttons, "New Profile", self._on_new_profile, small=True).grid(
            row=0, column=0, sticky="ew", padx=2
        )
        self._button(prof_buttons, "Duplicate", self._on_duplicate_profile, small=True).grid(
            row=0, column=1, sticky="ew", padx=2
        )
        self._button(prof_buttons, "Delete", self._on_delete_profile, style="danger", small=True).grid(
            row=0, column=2, sticky="ew", padx=2
        )
        row += 1

        io_buttons = Frame(sidebar, fg=COLORS["panel"])
        io_buttons.grid(row=row, column=0, sticky="ew", padx=14, pady=(0, 6))
        io_buttons.grid_columnconfigure(0, weight=1, uniform="iobtn")
        io_buttons.grid_columnconfigure(1, weight=1, uniform="iobtn")
        self._button(io_buttons, "Import…", self._on_import_profile, small=True).grid(
            row=0, column=0, sticky="ew", padx=2
        )
        self._button(io_buttons, "Export…", self._on_export_profile, small=True).grid(
            row=0, column=1, sticky="ew", padx=2
        )
        row += 1

        self.switch_button = self._button(
            sidebar, "Switch / Apply to Target", self._on_switch_apply, style="primary"
        )
        self.switch_button.grid(row=row, column=0, sticky="ew", padx=16, pady=(4, 4))
        row += 1
        Label(
            sidebar,
            "Applies the selected profile to the target opencode.json without modifying the saved profile.",
            style="small",
            wraplength=260,
        ).grid(row=row, column=0, sticky="w", padx=16, pady=(0, 8))
        row += 1

        _separator(sidebar).grid(row=row, column=0, sticky="ew", padx=16, pady=(8, 12))
        row += 1
        Label(sidebar, "TARGET", style="section").grid(row=row, column=0, sticky="w", padx=16)
        row += 1
        RadioButton(
            sidebar, text="Global  (~/.config/opencode/opencode.json)",
            variable=self.scope_var, value="global", command=self._on_target_change,
        ).grid(row=row, column=0, sticky="w", padx=16, pady=(4, 2))
        row += 1
        RadioButton(
            sidebar, text="Project Local  (<folder>/opencode.json)",
            variable=self.scope_var, value="project", command=self._on_target_change,
        ).grid(row=row, column=0, sticky="w", padx=16, pady=(2, 4))
        row += 1
        self.target_path_label = Label(sidebar, "", style="path", wraplength=260)
        self.target_path_label.grid(row=row, column=0, sticky="w", padx=16, pady=(2, 6))
        row += 1
        self.folder_button = self._button(
            sidebar, "Choose Folder…", self._on_choose_folder, action=False
        )
        self.folder_button.grid(row=row, column=0, sticky="w", padx=16, pady=(0, 4))
        row += 1
        self.folder_label = Label(sidebar, "", style="small", wraplength=260)
        self.folder_label.grid(row=row, column=0, sticky="w", padx=16, pady=(0, 8))
        row += 1

        sidebar.grid_rowconfigure(row, weight=1)
        row += 1
        Label(
            sidebar,
            "API keys live only in your 0600 profile and config files. Diff previews and status messages mask them.",
            style="small",
            wraplength=260,
        ).grid(row=row, column=0, sticky="sw", padx=16, pady=(8, 16))
        self._on_target_change()

    def _build_provider_panel(self, panel: Frame) -> None:
        body = Frame(panel, fg=COLORS["panel"])
        body.grid(row=0, column=0, sticky="nsew", padx=16, pady=12)
        body.grid_columnconfigure(0, weight=1)

        top = Frame(body, fg=COLORS["panel"])
        top.grid(row=0, column=0, sticky="ew")
        top.grid_columnconfigure(0, weight=1)
        Label(top, "Add / Edit Provider", style="heading").grid(row=0, column=0, sticky="w")
        Label(top, "Editing", style="muted").grid(row=0, column=1, sticky="e", padx=(0, 8))
        self.provider_combo = ComboBox(
            top, values=[NEW_PROVIDER_LABEL], textvariable=self.provider_select_var,
            command=self._on_provider_selected, width=270,
        )
        self.provider_combo.grid(row=0, column=2, sticky="e")

        form = Frame(body, fg=COLORS["panel"])
        form.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        form.grid_columnconfigure(1, weight=1)
        form.grid_columnconfigure(3, weight=1)

        Label(form, "Provider ID", style="muted", anchor="e").grid(
            row=0, column=0, sticky="e", padx=(0, 8), pady=4
        )
        self.pid_entry = Entry(form, textvariable=self.pid_var, placeholder="e.g. river")
        self.pid_entry.grid(row=0, column=1, sticky="ew", padx=(0, 16), pady=4)
        Label(form, "Display Name", style="muted", anchor="e").grid(
            row=0, column=2, sticky="e", padx=(0, 8), pady=4
        )
        self.name_entry = Entry(form, textvariable=self.name_var, placeholder="e.g. River AI")
        self.name_entry.grid(row=0, column=3, sticky="ew", pady=4)

        Label(form, "Base URL", style="muted", anchor="e").grid(
            row=1, column=0, sticky="e", padx=(0, 8), pady=4
        )
        self.base_url_entry = Entry(
            form, textvariable=self.base_url_var, placeholder="https://api.example.com/v1"
        )
        self.base_url_entry.grid(row=1, column=1, sticky="ew", padx=(0, 16), pady=4)
        Label(form, "Package", style="muted", anchor="e").grid(
            row=1, column=2, sticky="e", padx=(0, 8), pady=4
        )
        self.package_combo = ComboBox(
            form,
            values=[label for label, _pkg in ALLOWED_PACKAGES],
            textvariable=self.package_var,
        )
        self.package_combo.grid(row=1, column=3, sticky="ew", pady=4)

        Label(form, "API Key", style="muted", anchor="e").grid(
            row=2, column=0, sticky="e", padx=(0, 8), pady=4
        )
        api_cell = Frame(form, fg=COLORS["panel"])
        api_cell.grid(row=2, column=1, sticky="ew", padx=(0, 16), pady=4)
        api_cell.grid_columnconfigure(0, weight=1)
        self.api_key_entry = Entry(
            api_cell, textvariable=self.api_key_var, show="*", placeholder="sk-…"
        )
        self.api_key_entry.grid(row=0, column=0, sticky="ew")
        self.show_key_check = CheckBox(
            api_cell, text="Show", variable=self.show_key_var, command=self._on_show_key_toggle
        )
        self.show_key_check.grid(row=0, column=1, sticky="w", padx=(8, 0))
        Label(
            form, "Keys are masked in diff previews and status messages.", style="small"
        ).grid(row=2, column=2, columnspan=2, sticky="w", padx=(0, 0), pady=4)

        headers_header = Frame(body, fg=COLORS["panel"])
        headers_header.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        headers_header.grid_columnconfigure(0, weight=1)
        Label(headers_header, "CUSTOM HEADERS (OPTIONAL)", style="section").grid(
            row=0, column=0, sticky="w"
        )
        self.ua_preset_button = self._button(
            headers_header, self._ua_preset_text(), self._on_ua_preset, small=True, action=False
        )
        self.ua_preset_button.grid(row=0, column=1, sticky="e", padx=(4, 4))
        self._button(
            headers_header, "+ Add Header", self._on_add_header, small=True, action=False
        ).grid(row=0, column=2, sticky="e")

        self.headers_host = Frame(body, fg=COLORS["panel"])
        self.headers_host.grid(row=3, column=0, sticky="ew", pady=(4, 0))
        self.headers_host.grid_columnconfigure(0, weight=1)
        self.headers_empty_label = Label(
            self.headers_host, "No custom headers. Use the preset for a matching User-Agent.", style="small"
        )
        self.headers_empty_label.grid(row=0, column=0, sticky="w", pady=2)

        actions = Frame(body, fg=COLORS["panel"])
        actions.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        actions.grid_columnconfigure(1, weight=1)
        self.fetch_button = self._button(
            actions, "Fetch Models", self._on_fetch_models, style="primary"
        )
        self.fetch_button.grid(row=0, column=0, sticky="w")
        self.fetch_info_label = Label(actions, "Fetch models to populate the picker.", style="small")
        self.fetch_info_label.grid(row=0, column=1, sticky="w", padx=(10, 10))
        self.reset_button = self._button(
            actions, "Reset", self._on_reset_provider, style="ghost", action=False
        )
        self.reset_button.grid(row=0, column=2, sticky="e", padx=(0, 4))
        self.save_provider_button = self._button(
            actions, "Save Provider", self._on_save_provider, style="success", action=False
        )
        self.save_provider_button.grid(row=0, column=3, sticky="e", padx=(0, 4))
        self.remove_provider_button = self._button(
            actions, "Remove", self._on_remove_provider, style="danger", action=False
        )
        self.remove_provider_button.grid(row=0, column=4, sticky="e")

    def _build_models_panel(self, panel: Frame) -> None:
        body = Frame(panel, fg=COLORS["panel"])
        body.grid(row=0, column=0, sticky="nsew", padx=16, pady=12)
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(3, weight=1)

        top = Frame(body, fg=COLORS["panel"])
        top.grid(row=0, column=0, sticky="ew")
        top.grid_columnconfigure(0, weight=1)
        Label(top, "Model Picker", style="heading").grid(row=0, column=0, sticky="w")
        self.model_count_label = Label(top, "0 selected", style="muted")
        self.model_count_label.grid(row=0, column=1, sticky="e")

        controls = Frame(body, fg=COLORS["panel"])
        controls.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        controls.grid_columnconfigure(0, weight=1)
        self.search_entry = Entry(
            controls, textvariable=self.search_var, placeholder="Search models…"
        )
        self.search_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self._button(controls, "Select All", self._on_select_all, small=True).grid(
            row=0, column=1, padx=2
        )
        self._button(controls, "Clear", self._on_clear_models, small=True).grid(
            row=0, column=2, padx=2
        )
        self.probe_button = self._button(
            controls, "Probe Selected", self._on_probe_selected, style="primary"
        )
        self.probe_button.grid(row=0, column=3, padx=(8, 0))

        default_row = Frame(body, fg=COLORS["panel"])
        default_row.grid(row=2, column=0, sticky="ew", pady=(4, 0))
        default_row.grid_columnconfigure(1, weight=1)
        Label(default_row, "Default model", style="muted").grid(
            row=0, column=0, sticky="w", padx=(0, 8)
        )
        self.default_combo = ComboBox(
            default_row,
            values=[NO_DEFAULT_LABEL],
            textvariable=self.default_model_var,
            command=self._on_default_selected,
        )
        self.default_combo.grid(row=0, column=1, sticky="ew")

        self.rows_scroll = Scrollable(body, height=240)
        self.rows_scroll.grid(row=3, column=0, sticky="nsew", pady=(8, 8))
        self.rows_host = self.rows_scroll.body
        self.rows_host.grid_columnconfigure(0, weight=1)

        settings = Frame(body, fg=COLORS["panel2"])
        settings.grid(row=4, column=0, sticky="ew")
        settings.grid_columnconfigure(1, weight=1)

        settings_head = Frame(settings, fg=COLORS["panel2"])
        settings_head.grid(row=0, column=0, columnspan=6, sticky="ew", padx=10, pady=(8, 0))
        settings_head.grid_columnconfigure(1, weight=1)
        Label(settings_head, "MODEL SETTINGS", style="section").grid(row=0, column=0, sticky="w")
        self.edit_model_label = Label(
            settings_head, "Select a model and click Edit to change its name or output limit.", style="small"
        )
        self.edit_model_label.grid(row=0, column=1, sticky="w", padx=(10, 0))

        Label(settings, "Display Name", style="small").grid(
            row=1, column=0, sticky="w", padx=(10, 6), pady=(6, 8)
        )
        self.edit_name_entry = Entry(settings, textvariable=self.edit_name_var, state="disabled")
        self.edit_name_entry.grid(row=1, column=1, sticky="ew", pady=(6, 8))
        Label(settings, "limit.output", style="small").grid(
            row=1, column=2, sticky="w", padx=(12, 6), pady=(6, 8)
        )
        self.edit_limit_entry = Entry(settings, textvariable=self.edit_limit_var, width=8, state="disabled")
        self.edit_limit_entry.grid(row=1, column=3, sticky="w", pady=(6, 8))
        self.edit_apply_button = self._button(
            settings, "Apply", self._on_apply_model_settings, style="primary", small=True, action=False
        )
        self.edit_apply_button.grid(row=1, column=4, padx=(10, 4), pady=(6, 8))
        self.edit_default_button = self._button(
            settings, "Set Default", self._on_set_editing_as_default, style="secondary", small=True, action=False
        )
        self.edit_default_button.grid(row=1, column=5, padx=(0, 10), pady=(6, 8))
        self._set_edit_controls_enabled(False)

    def _build_bottom_bar(self, bottom: Frame) -> None:
        inner = Frame(bottom, fg=COLORS["panel"])
        inner.grid(row=0, column=0, sticky="ew", padx=16, pady=10)
        inner.grid_columnconfigure(0, weight=1)
        self.status_label = Label(inner, "Ready.", style="status_info", wraplength=1100)
        self.status_label.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))

        left = Frame(inner, fg=COLORS["panel"])
        left.grid(row=1, column=0, sticky="w")
        CheckBox(
            left,
            text="After saving, run `opencode reload`",
            variable=self.reload_var,
        ).grid(row=0, column=0, sticky="w")

        right = Frame(inner, fg=COLORS["panel"])
        right.grid(row=1, column=1, sticky="e")
        self.restore_button = self._button(
            right, "Restore Backup…", self._on_restore_backup
        )
        self.restore_button.grid(row=0, column=0, padx=(0, 6))
        self.preview_button = self._button(
            right, "Preview Diff", self._on_preview_diff
        )
        self.preview_button.grid(row=0, column=1, padx=(0, 6))
        self.save_button = self._button(
            right, "Save & Apply", self._on_save_and_apply, style="success"
        )
        self.save_button.grid(row=0, column=2)

    def _ua_preset_text(self) -> str:
        if self.opencode_version:
            return f"Preset: User-Agent: opencode/{self.opencode_version}"
        return "Preset: User-Agent (opencode version unknown)"

    # -- events, busy state, status -----------------------------------------

    def _on_close(self) -> None:
        self._closed = True
        try:
            self.root.destroy()
        except Exception:
            pass

    def _post(self, callback: Callable[[], Any]) -> None:
        if not self._closed:
            self._events.put(callback)

    def pump_events(self) -> int:
        """Run queued UI-thread callbacks once (also used by tests)."""
        count = 0
        while True:
            try:
                callback = self._events.get_nowait()
            except queue.Empty:
                break
            count += 1
            try:
                callback()
            except Exception as exc:  # keep the UI alive if a callback fails
                self.set_status(f"Internal UI error: {type(exc).__name__}: {exc}", "error")
        return count

    def _drain_events(self) -> None:
        if self._closed:
            return
        self.pump_events()
        try:
            self.root.after(EVENT_POLL_MS, self._drain_events)
        except Exception:
            pass

    def _set_busy(self, delta: int, message: str | None = None) -> None:
        self._busy = max(0, self._busy + delta)
        state = "disabled" if self._busy > 0 else "normal"
        for button in self._action_buttons:
            try:
                button.set_state(state)
            except Exception:
                pass
        if message:
            self.set_status(message, "info")

    def _run_worker(
        self,
        work: Callable[[], Any],
        on_done: Callable[[Any], None],
        *,
        on_error: Callable[[BaseException], None] | None = None,
        start_message: str | None = None,
    ) -> None:
        """Run ``work`` off the UI thread; deliver the result via the event queue."""
        self._set_busy(1, start_message)

        def runner() -> None:
            try:
                result = work()
            except BaseException as exc:  # deliver everything to the UI thread
                def fail(exc: BaseException = exc) -> None:
                    self._set_busy(-1)
                    handler = on_error or self._default_worker_error
                    try:
                        handler(exc)
                    except Exception as inner:
                        self.set_status(f"Error handler failed: {inner}", "error")

                self._post(fail)
                return

            def finish(result: Any = result) -> None:
                self._set_busy(-1)
                try:
                    on_done(result)
                except Exception as exc:
                    self.set_status(f"Unexpected error: {type(exc).__name__}: {exc}", "error")

            self._post(finish)

        threading.Thread(target=runner, daemon=True, name="opencode-profiles-worker").start()

    def _default_worker_error(self, exc: BaseException) -> None:
        self.set_status(f"Operation failed: {exc}", "error")

    def set_status(self, message: str, tone: str = "info") -> None:
        self._status_text = message
        self.status_label.set_text(message)
        self.status_label.set_style(f"status_{tone}" if tone in ("info", "ok", "warn", "error") else "status_info")
        if self._status_job is not None:
            try:
                self.root.after_cancel(self._status_job)
            except Exception:
                pass
            self._status_job = None

    # -- modal dialogs -------------------------------------------------------

    def _dialog(self, title: str, width: int, height: int) -> Any:
        if _USE_CTK:
            win = _CTK.CTkToplevel(self.root)
            win.configure(fg_color=COLORS["bg"])
        else:
            win = _TK.Toplevel(self.root)
            win.configure(bg=COLORS["bg"])
        win.title(title)
        win.resizable(False, False)
        try:
            win.transient(self.root)
        except Exception:
            pass
        try:
            self.root.update_idletasks()
            rx = self.root.winfo_rootx()
            ry = self.root.winfo_rooty()
            rw = self.root.winfo_width()
            rh = self.root.winfo_height()
            x = rx + max(0, (rw - width) // 2)
            y = ry + max(0, (rh - height) // 2)
        except Exception:
            x, y = 100, 100
        win.geometry(f"{width}x{height}+{x}+{y}")
        wrapper = Frame.__new__(Frame)
        wrapper._w = win
        wrapper._bg = COLORS["bg"]
        return win, wrapper

    def _present_dialog(self, win: Any) -> None:
        try:
            win.update_idletasks()
            win.deiconify()
            win.lift()
            win.focus_force()
        except Exception:
            pass
        try:
            win.grab_set()
        except Exception:
            pass

    def _show_message(self, title: str, message: str, kind: str = "info") -> None:
        win, body = self._dialog(title, 560, 240)
        result: dict[str, Any] = {"ok": False}

        def close() -> None:
            result["ok"] = True
            try:
                win.grab_release()
            except Exception:
                pass
            win.destroy()

        Label(body, title, style="heading").pack(anchor="w", padx=20, pady=(18, 6))
        Label(body, message, style="body", wraplength=510, justify="left").pack(
            anchor="w", padx=20, pady=(0, 12)
        )
        Button(body, "OK", close, style="danger" if kind == "error" else "primary").pack(
            anchor="e", padx=20, pady=(0, 16)
        )
        win.bind("<Return>", lambda _e: close())
        win.bind("<Escape>", lambda _e: close())
        self._present_dialog(win)
        self.root.wait_window(win)

    def _confirm(
        self,
        title: str,
        message: str,
        *,
        confirm_text: str = "Confirm",
        confirm_style: str = "primary",
    ) -> bool:
        win, body = self._dialog(title, 560, 250)
        result = {"ok": False}

        def finish(value: bool) -> None:
            result["ok"] = value
            try:
                win.grab_release()
            except Exception:
                pass
            win.destroy()

        Label(body, title, style="heading").pack(anchor="w", padx=20, pady=(18, 6))
        Label(body, message, style="body", wraplength=510, justify="left").pack(
            anchor="w", padx=20, pady=(0, 12)
        )
        buttons = Frame(body, fg=COLORS["bg"])
        buttons.pack(anchor="e", padx=20, pady=(0, 16))
        Button(buttons, "Cancel", lambda: finish(False), style="secondary").pack(side="left", padx=(0, 8))
        Button(buttons, confirm_text, lambda: finish(True), style=confirm_style).pack(side="left")
        win.bind("<Escape>", lambda _e: finish(False))
        win.bind("<Return>", lambda _e: finish(True))
        self._present_dialog(win)
        self.root.wait_window(win)
        return bool(result["ok"])

    def _ask_string(
        self,
        title: str,
        prompt: str,
        *,
        initial: str = "",
        ok_text: str = "Create",
        secret: bool = False,
        validate: Callable[[str], str | None] | None = None,
        empty_message: str = "Please enter a value.",
    ) -> str | None:
        win, body = self._dialog(title, 520, 240)
        result: dict[str, str | None] = {"value": None}
        value_var = self._var_str(initial)

        def finish(value: str | None) -> None:
            result["value"] = value
            try:
                win.grab_release()
            except Exception:
                pass
            win.destroy()

        def ok() -> None:
            value = value_var.get().strip()
            if not value:
                error_label.set_text(empty_message)
                error_label.set_style("status_error")
                return
            if validate is not None:
                problem = validate(value)
                if problem:
                    error_label.set_text(problem)
                    error_label.set_style("status_error")
                    return
            finish(value)

        Label(body, title, style="heading").pack(anchor="w", padx=20, pady=(18, 4))
        Label(body, prompt, style="muted", wraplength=480).pack(anchor="w", padx=20, pady=(0, 8))
        entry = Entry(body, textvariable=value_var, show="*" if secret else None)
        entry.pack(fill="x", padx=20, pady=(0, 4))
        error_label = Label(body, "", style="small", wraplength=480)
        error_label.pack(anchor="w", padx=20)
        buttons = Frame(body, fg=COLORS["bg"])
        buttons.pack(anchor="e", padx=20, pady=(6, 16))
        Button(buttons, "Cancel", lambda: finish(None), style="secondary").pack(side="left", padx=(0, 8))
        Button(buttons, ok_text, ok, style="primary").pack(side="left")
        win.bind("<Return>", lambda _e: ok())
        win.bind("<Escape>", lambda _e: finish(None))
        self._present_dialog(win)
        try:
            entry.focus_set()
        except Exception:
            pass
        self.root.wait_window(win)
        return result["value"]

    # -- target selection ----------------------------------------------------

    def _short_path(self, path: Path) -> str:
        try:
            home = Path.home()
            return "~/" + str(path.relative_to(home))
        except Exception:
            return str(path)

    def _target_path(self) -> Path | None:
        if self.scope_var.get() == "project":
            folder = self.project_dir_var.get().strip()
            if not folder:
                return None
            return project_config_path(folder)
        return global_config_path()

    def _on_target_change(self, *_args: Any) -> None:
        if not hasattr(self, "target_path_label"):
            return
        path = self._target_path()
        if self.scope_var.get() == "project":
            if path is None:
                self.target_path_label.set_text("No project folder selected — choose a folder.")
                self.folder_label.set_text("")
            else:
                self.target_path_label.set_text(self._short_path(path))
                self.folder_label.set_text("Project-local config (opencode.json in the chosen folder).")
        else:
            self.target_path_label.set_text(self._short_path(global_config_path()))
            self.folder_label.set_text("Using the global OpenCode config.")
        if getattr(self, "_ui_ready", False):
            self._legacy_dismissed_for = None
            self._refresh_legacy_banner()
            self._schedule_target_checks()

    def _schedule_target_checks(self, delay: int = 80) -> None:
        if not getattr(self, "_ui_ready", False) or self._closed:
            return
        if self._target_check_job is not None:
            try:
                self.root.after_cancel(self._target_check_job)
            except Exception:
                pass
        self._target_check_job = self.root.after(delay, self._run_scheduled_target_check)

    def _run_scheduled_target_check(self) -> None:
        self._target_check_job = None
        if not self._closed and getattr(self, "_ui_ready", False):
            self._refresh_target_checks(show_dialog=True)

    def _startup_target_check(self) -> None:
        if not self._closed:
            self._refresh_target_checks(show_dialog=True)

    def _refresh_target_checks(self, *, show_dialog: bool = False) -> None:
        """Refresh the legacy banner and check the target config for corruption."""
        self._refresh_legacy_banner()
        target = self._target_path()
        if target is None:
            return
        try:
            read_config(target)
        except ConfigReadError as exc:
            key = str(target)
            if show_dialog and key not in self._corrupt_warned:
                self._corrupt_warned.add(key)
                self._offer_restore_corrupt_target(target, str(exc))
        else:
            self._corrupt_warned.discard(str(target))

    def _offer_restore_corrupt_target(self, target: Path, error: str) -> None:
        """Show a clear error for a corrupted target and offer the latest backup."""
        short = self._short_path(target)
        self.set_status(f"Invalid JSON in {short}: {error}", "error")
        backup = latest_backup(target)
        if backup is None:
            self._show_message(
                "Invalid opencode.json",
                f"Could not load {short}:\n\n{error}\n\n"
                "No backups were found next to this file. Fix the JSON manually or restore "
                "a backup from elsewhere.",
                "error",
            )
            return
        restore = self._confirm(
            "Invalid opencode.json",
            f"Could not load {short}:\n\n{error}\n\n"
            f"Restore the latest backup '{backup.name}' ({backup.meta_text})? "
            "The corrupted file is backed up first.",
            confirm_text="Restore Latest Backup",
            confirm_style="danger",
        )
        if restore:
            self._run_restore(target, backup.path)

    def _refresh_legacy_banner(self) -> None:
        if not hasattr(self, "legacy_banner"):
            return
        target = self._target_path()
        self._legacy_target = target
        self._legacy_candidates = []
        if target is None:
            self.legacy_banner.grid_remove()
            return
        try:
            data = read_config(target)
        except ConfigReadError:
            self.legacy_banner.grid_remove()
            return
        candidates = detect_legacy_providers(data)
        pending = [c for c in candidates if not c.already_migrated]
        self._legacy_candidates = pending
        if not pending or self._legacy_dismissed_for == str(target):
            self.legacy_banner.grid_remove()
            return
        summary = ", ".join(
            f"{c.provider_id} ({c.npm or 'no npm / v1'})" for c in pending
        )
        self.legacy_banner_label.set_text(
            f"Legacy v1 'provider' entries detected in {self._short_path(target)}: "
            f"{summary}. They were left untouched — review to preview a masked diff and "
            "optionally migrate selected entries to v2 'providers'."
        )
        self.legacy_banner.grid()

    def _dismiss_legacy_banner(self) -> None:
        if self._legacy_target is not None:
            self._legacy_dismissed_for = str(self._legacy_target)
        self.legacy_banner.grid_remove()

    def _config_secrets(self, data: Mapping[str, Any] | None) -> list[str]:
        secrets: list[str] = []

        def add(value: Any) -> None:
            if isinstance(value, str) and value and value not in secrets:
                secrets.append(value)

        if not isinstance(data, Mapping):
            return secrets
        legacy = data.get("provider")
        if isinstance(legacy, Mapping):
            for entry in legacy.values():
                if isinstance(entry, Mapping):
                    options = entry.get("options")
                    if isinstance(options, Mapping):
                        add(options.get("apiKey"))
        providers = data.get("providers")
        if isinstance(providers, Mapping):
            for entry in providers.values():
                if isinstance(entry, Mapping):
                    settings = entry.get("settings")
                    if isinstance(settings, Mapping):
                        add(settings.get("apiKey"))
        return secrets

    def _on_review_legacy(self) -> None:
        target = self._target_path()
        if target is None:
            self.set_status("Choose a project folder first (Target → Project Local).", "warn")
            return
        self._show_legacy_migration_modal(target)

    def _show_legacy_migration_modal(self, target: Path) -> None:
        try:
            initial_data = read_config(target)
        except ConfigReadError as exc:
            self._offer_restore_corrupt_target(target, str(exc))
            return
        candidates = [
            c for c in detect_legacy_providers(initial_data) if not c.already_migrated
        ]
        if not candidates:
            self._refresh_legacy_banner()
            self.set_status(
                "No legacy 'provider' entries need migration in the target config.",
                "info",
            )
            return

        win, body = self._dialog("Migrate Legacy Providers (v1 → v2)", 980, 720)
        win.resizable(True, True)
        state: dict[str, Any] = {"migrate": False, "ids": [], "remove": False}
        select_vars: dict[str, Any] = {}
        remove_var = self._var_bool(False)

        def close() -> None:
            try:
                win.grab_release()
            except Exception:
                pass
            win.destroy()

        def selected_ids() -> list[str]:
            return [
                c.provider_id
                for c in candidates
                if c.migratable and bool(select_vars[c.provider_id].get())
            ]

        preview_area = TextArea(body, height=230, readonly=True, mono=True)

        def update_preview() -> None:
            ids = selected_ids()
            remove = bool(remove_var.get())
            if not ids:
                preview_area.set_text(
                    "Select at least one legacy provider to preview the masked diff. "
                    "Entries with issues are disabled until fixed in the file."
                )
                return
            try:
                fresh = read_config(target)
                after = migrate_legacy_providers(
                    fresh, ids, remove_from_legacy=remove
                )
            except (ConfigError, ProfileValidationError) as exc:
                preview_area.set_text(f"Cannot migrate this selection yet:\n{exc}")
                return
            before_text = format_config(fresh)
            after_text = format_config(after)
            diff = unified_diff(before_text, after_text, filename=target.name)
            secrets = self._config_secrets(fresh) + self._config_secrets(after)
            preview_area.set_text(
                mask_diff(diff, secrets)
                if diff
                else "No changes — the selected entries are already migrated."
            )

        Label(body, "Migrate Legacy Providers", style="heading").pack(
            anchor="w", padx=20, pady=(16, 2)
        )
        Label(
            body,
            "Legacy entries are never deleted automatically. Pick the entries to copy into v2 "
            "'providers'; the preview masks every API key.",
            style="muted",
            wraplength=920,
        ).pack(anchor="w", padx=20, pady=(0, 8))

        list_host = Frame(body, fg=COLORS["panel2"])
        list_host.pack(fill="x", padx=20, pady=(0, 8))
        list_host.grid_columnconfigure(0, weight=1)
        for index, candidate in enumerate(candidates):
            row = Frame(list_host, fg=COLORS["panel2"])
            row.grid(row=index, column=0, sticky="ew", padx=10, pady=4)
            row.grid_columnconfigure(0, weight=1)
            var = self._var_bool(candidate.migratable)
            select_vars[candidate.provider_id] = var
            check = CheckBox(
                row,
                text=(
                    f"{candidate.provider_id}  ·  {candidate.npm or 'no npm'}  →  "
                    f"{candidate.package_label}  ·  {len(candidate.models)} model(s)"
                ),
                variable=var,
                command=update_preview,
            )
            check.grid(row=0, column=0, sticky="w", pady=2)
            if not candidate.migratable:
                check.set_state("disabled")
            issue_text = "; ".join(candidate.issues) if candidate.issues else (
                f"Display name: {candidate.name}. Base URL: {candidate.base_url}"
            )
            Label(row, issue_text, style="small", wraplength=850).grid(
                row=1, column=0, sticky="w", padx=(26, 0)
            )

        remove_check = CheckBox(
            list_host,
            text="After migrating, remove the selected entries from the legacy 'provider' section",
            variable=remove_var,
            command=update_preview,
        )
        remove_check.grid(row=len(candidates), column=0, sticky="w", padx=12, pady=(4, 10))

        Label(body, "PREVIEW (API KEYS MASKED)", style="section").pack(
            anchor="w", padx=20, pady=(2, 2)
        )
        preview_area.pack(fill="both", expand=True, padx=20, pady=(0, 8))
        update_preview()

        def migrate_now() -> None:
            ids = selected_ids()
            if not ids:
                preview_area.set_text("Select at least one legacy provider to migrate.")
                return
            state["migrate"] = True
            state["ids"] = ids
            state["remove"] = bool(remove_var.get())
            close()

        buttons = Frame(body, fg=COLORS["bg"])
        buttons.pack(anchor="e", padx=20, pady=(0, 14))
        Button(buttons, "Close", close, style="secondary").pack(side="left", padx=(0, 8))
        Button(buttons, "Migrate Selected", migrate_now, style="primary").pack(side="left")
        win.bind("<Escape>", lambda _e: close())
        self._present_dialog(win)
        self.root.wait_window(win)

        if not state["migrate"]:
            return
        ids = list(state["ids"])
        remove = bool(state["remove"])

        def work() -> ApplyResult:
            plan = plan_legacy_migration(target, ids, remove_from_legacy=remove)
            return apply_plan(plan)

        def done(result: ApplyResult) -> None:
            self._legacy_dismissed_for = None
            self._corrupt_warned.discard(str(target))
            self._refresh_legacy_banner()
            short_target = self._short_path(result.target)
            if not result.changed:
                self.set_status(
                    f"No changes — {short_target} already contains the selected v2 providers.",
                    "info",
                )
                return
            backup_text = (
                f" Backup: {result.backup_path.name}." if result.backup_path else ""
            )
            removed_text = (
                " Removed the migrated entries from legacy 'provider'."
                if remove
                else " Legacy 'provider' entries were kept untouched."
            )
            self.set_status(
                f"Migrated {len(ids)} legacy provider(s) to v2 'providers' in "
                f"{short_target}.{backup_text}{removed_text}",
                "ok",
            )

        def fail(exc: BaseException) -> None:
            if isinstance(exc, ConfigReadError):
                self._offer_restore_corrupt_target(target, str(exc))
                return
            self.set_status(f"Legacy migration failed: {exc}", "error")
            self._show_message("Legacy migration failed", str(exc), "error")

        self._run_worker(
            work,
            done,
            on_error=fail,
            start_message=f"Migrating {len(ids)} legacy provider(s)…",
        )

    def _on_choose_folder(self) -> None:
        from tkinter import filedialog

        initial = self.project_dir_var.get().strip() or self._last_dir or str(Path.home())
        folder = filedialog.askdirectory(
            parent=self.root, initialdir=initial, title="Choose project folder", mustexist=True
        )
        if not folder:
            return
        self._last_dir = folder
        self.project_dir_var.set(folder)
        self.scope_var.set("project")
        self._on_target_change()
        self.set_status(f"Project target set to {self._short_path(project_config_path(folder))}.", "info")

    # -- profile list and selection -----------------------------------------

    def _bind_profile_combo(self) -> None:
        self.profile_combo.set_command(self._on_profile_selected)

    def _create_fresh_default(self) -> None:
        self.profile = Profile(name="default", model="", providers={})
        self.loaded_slug = None
        self._current_profile_label = None
        self._profile_dirty = False
        self._reload_profile_options()
        if self._current_profile_label is not None:
            self._suppress = True
            self.profile_combo.set(self._current_profile_label)
            self._suppress = False
        self._reset_provider_selector_for_profile()
        self._load_draft(None)

    def _init_profiles(self) -> None:
        self._reload_profile_options()
        if self._current_profile_label and self._current_profile_label in self._profile_options:
            option = self._profile_options[self._current_profile_label]
            if option.profile is not None:
                self._activate_option(option)
                return
        self._create_fresh_default()

    def _reload_profile_options(self) -> None:
        options: dict[str, _ProfileOption] = {}
        for slug in self.store.list_profiles():
            try:
                stored = self.store.load(slug)
            except ProfileStorageError as exc:
                label = f"{slug} (unreadable)"
                options[label] = _ProfileOption(label=label, slug=slug, profile=None, error=str(exc))
                continue
            label = stored.name or slug
            if label in options:
                label = f"{label} ({slug})"
            options[label] = _ProfileOption(label=label, slug=slug, profile=stored)

        current: str | None = None
        if self.profile is not None:
            if self.loaded_slug is None:
                base = self.profile.name or "default"
                label = base
                counter = 2
                while label in options:
                    label = f"{base} ({counter})"
                    counter += 1
                options[label] = _ProfileOption(label=label, slug=None, profile=self.profile)
                current = label
            else:
                for lbl, opt in options.items():
                    if opt.slug == self.loaded_slug and opt.profile is not None:
                        current = lbl
                        break
        if current is None and options:
            current = next(iter(options))

        self._profile_options = options
        self._current_profile_label = current
        labels = list(options)
        self._suppress = True
        self.profile_combo.set_values(labels)
        if current is not None:
            self.profile_combo.set(current)
        self._suppress = False

    def _revert_profile_combo(self) -> None:
        self._suppress = True
        if self._current_profile_label is not None:
            self.profile_combo.set(self._current_profile_label)
        self._suppress = False

    def _on_profile_selected(self, label: str) -> None:
        if self._suppress or not label or label == self._current_profile_label:
            return
        option = self._profile_options.get(label)
        if option is None:
            self._revert_profile_combo()
            return
        if option.error or option.profile is None:
            self._revert_profile_combo()
            self.set_status(f"Cannot load profile: {option.error}", "error")
            self._show_message("Unreadable profile", option.error or "The profile file is invalid.", "error")
            return
        if not self._confirm_discard_changes():
            self._revert_profile_combo()
            return
        self._activate_option(option)

    def _confirm_discard_changes(self) -> bool:
        if not (self._provider_dirty or self._profile_dirty):
            return True
        return self._confirm(
            "Discard unsaved changes?",
            "The current profile has unsaved edits. Discard them and continue?",
            confirm_text="Discard",
            confirm_style="danger",
        )

    def _activate_option(self, option: _ProfileOption) -> None:
        assert option.profile is not None
        self.profile = option.profile
        self.loaded_slug = option.slug
        self._current_profile_label = option.label
        self._profile_dirty = False
        self._suppress = True
        self.profile_combo.set(option.label)
        self._suppress = False
        self._reset_provider_selector_for_profile()
        first_pid = next(iter(self.profile.providers), None)
        self._set_provider_combo(first_pid or NEW_PROVIDER_LABEL)
        self._load_draft(first_pid)
        self.set_status(f"Loaded profile '{self.profile.name}'.", "info")

    def _profile_slugs(self) -> set[str]:
        return {opt.slug for opt in self._profile_options.values() if opt.slug}

    def _validate_new_profile_name(self, name: str) -> str | None:
        try:
            slug = slugify_profile_name(name)
        except ProfileStorageError as exc:
            return str(exc)
        if slug in self._profile_slugs():
            return f"A profile named {name!r} already exists."
        return None

    def _on_new_profile(self) -> None:
        name = self._ask_string("New Profile", "Profile name:", ok_text="Create")
        if name is None:
            return
        problem = self._validate_new_profile_name(name)
        if problem:
            self.set_status(problem, "error")
            self._show_message("Cannot create profile", problem, "error")
            return
        if not self._confirm_discard_changes():
            return
        self.profile = Profile(name=name, model="", providers={})
        self.loaded_slug = None
        self._current_profile_label = None
        self._profile_dirty = False
        self._reload_profile_options()
        if self._current_profile_label is not None:
            self._suppress = True
            self.profile_combo.set(self._current_profile_label)
            self._suppress = False
        self._reset_provider_selector_for_profile()
        self._load_draft(None)
        self.set_status(f"Created profile '{name}'. Add a provider, then Save & Apply.", "ok")

    def _on_duplicate_profile(self) -> None:
        if self.profile is None:
            return
        if not self._commit_provider_draft(show_status=False):
            return
        if not self.profile.providers:
            self.set_status("Add a provider before duplicating this profile.", "warn")
            return
        name = self._ask_string(
            "Duplicate Profile",
            f"New name for a copy of '{self.profile.name}':",
            initial=f"{self.profile.name} copy",
            ok_text="Duplicate",
        )
        if name is None:
            return
        problem = self._validate_new_profile_name(name)
        if problem:
            self.set_status(problem, "error")
            self._show_message("Cannot duplicate profile", problem, "error")
            return
        duplicate = copy.deepcopy(self.profile)
        duplicate.name = name
        try:
            self.store.save(duplicate, overwrite=False)
        except (ProfileStorageError, ProfileValidationError) as exc:
            self.set_status(f"Cannot duplicate profile: {exc}", "error")
            self._show_message("Cannot duplicate profile", str(exc), "error")
            return
        self.profile = duplicate
        self.loaded_slug = slugify_profile_name(duplicate.name)
        self._current_profile_label = None
        self._profile_dirty = False
        self._reload_profile_options()
        option = self._profile_options.get(self._current_profile_label or "")
        if option is not None and option.profile is not None:
            self._activate_option(option)
        self.set_status(f"Duplicated profile as '{duplicate.name}'.", "ok")

    def _on_delete_profile(self) -> None:
        if self.profile is None:
            return
        name = self.profile.name
        if self.loaded_slug is None:
            if not self._confirm(
                "Discard profile?",
                f"'{name}' has not been saved to the profile store. Discard it?",
                confirm_text="Discard",
                confirm_style="danger",
            ):
                return
            self.profile = None
            self._current_profile_label = None
            self._reload_profile_options()
            if self._current_profile_label and self._current_profile_label in self._profile_options:
                option = self._profile_options[self._current_profile_label]
                if option.profile is not None:
                    self._activate_option(option)
                    return
            self._create_fresh_default()
            self.set_status(f"Discarded unsaved profile '{name}'.", "info")
            return
        if not self._confirm(
            "Delete profile?",
            f"Delete profile '{name}'?\n\nThe profile file is moved to a timestamped backup in the profile store.",
            confirm_text="Delete",
            confirm_style="danger",
        ):
            return
        try:
            backup = self.store.delete(self.loaded_slug)
        except ProfileStorageError as exc:
            self.set_status(f"Cannot delete profile: {exc}", "error")
            self._show_message("Cannot delete profile", str(exc), "error")
            return
        self.profile = None
        self._current_profile_label = None
        self._reload_profile_options()
        if self._current_profile_label and self._current_profile_label in self._profile_options:
            option = self._profile_options[self._current_profile_label]
            if option.profile is not None:
                self._activate_option(option)
            else:
                self._create_fresh_default()
        else:
            self._create_fresh_default()
        suffix = f" (backup: {backup.name})" if backup is not None else ""
        self.set_status(f"Deleted profile '{name}'{suffix}.", "ok")

    # -- sanitized export / import ------------------------------------------

    def _on_export_profile(self) -> None:
        if self.profile is None:
            return
        if not self._commit_provider_draft(show_status=False):
            self._show_message("Cannot export", self._status_text, "error")
            return
        errors = self.profile.validation_errors()
        if errors:
            message = "Cannot export: " + "; ".join(errors)
            self.set_status(message, "error")
            self._show_message("Cannot export profile", message, "error")
            return
        from tkinter import filedialog

        try:
            default_slug = slugify_profile_name(self.profile.name)
        except ProfileStorageError:
            default_slug = "profile"
        initial = self._last_dir or str(Path.home())
        chosen = filedialog.asksaveasfilename(
            parent=self.root,
            title="Export Sanitized Profile",
            initialdir=initial,
            initialfile=f"{default_slug}.json",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not chosen:
            return
        try:
            path = export_sanitized_profile(self.profile, chosen)
        except (ProfileValidationError, ConfigError, OSError) as exc:
            self.set_status(f"Export failed: {exc}", "error")
            self._show_message("Export failed", str(exc), "error")
            return
        self._last_dir = str(path.parent)
        self.set_status(
            f"Exported sanitized profile '{self.profile.name}' to {path} "
            f"(API keys replaced with {API_KEY_PLACEHOLDER}).",
            "ok",
        )

    def _on_import_profile(self) -> None:
        from tkinter import filedialog

        initial = self._last_dir or str(Path.home())
        chosen = filedialog.askopenfilename(
            parent=self.root,
            title="Import Profile JSON",
            initialdir=initial,
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not chosen:
            return
        source_path = Path(chosen)
        self._last_dir = str(source_path.parent)
        try:
            text = source_path.read_text(encoding="utf-8")
            data = json.loads(text)
        except OSError as exc:
            message = f"Cannot read {source_path}: {exc}"
            self.set_status(message, "error")
            self._show_message("Import failed", message, "error")
            return
        except json.JSONDecodeError as exc:
            message = (
                f"{source_path.name} is not valid JSON: {exc.msg} "
                f"(line {exc.lineno}, column {exc.colno})"
            )
            self.set_status(message, "error")
            self._show_message("Import failed", message, "error")
            return
        if not isinstance(data, dict):
            message = f"{source_path.name} must contain a JSON object at the top level."
            self.set_status(message, "error")
            self._show_message("Import failed", message, "error")
            return
        if not self._confirm_discard_changes():
            return

        pending = exported_placeholder_providers(data)
        api_keys: dict[str, str] = {}
        for provider_id in pending:
            key = self._ask_string(
                f"API Key for '{provider_id}'",
                f"This sanitized profile has {API_KEY_PLACEHOLDER} for provider "
                f"'{provider_id}'. Enter its API key — it is stored only in your 0600 profile:",
                ok_text="Continue",
                secret=True,
                empty_message="An API key is required to import this provider.",
            )
            if key is None:
                self.set_status("Import cancelled.", "info")
                return
            api_keys[provider_id] = key

        default_name = data.get("name")
        if not isinstance(default_name, str) or not default_name.strip():
            default_name = source_path.stem

        def validate_name(value: str) -> str | None:
            return self._validate_new_profile_name(value)

        name = self._ask_string(
            "Import Profile",
            f"Profile name for the imported file '{source_path.name}':",
            initial=default_name,
            ok_text="Import",
            validate=validate_name,
            empty_message="Profile name is required.",
        )
        if name is None:
            self.set_status("Import cancelled.", "info")
            return
        try:
            profile = import_profile(data, api_keys=api_keys, name=name)
            slug = slugify_profile_name(profile.name)
            self.store.save(profile, overwrite=False)
        except (ProfileStorageError, ProfileValidationError) as exc:
            message = f"Import failed: {exc}"
            self.set_status(message, "error")
            self._show_message("Import failed", message, "error")
            return

        self._profile_dirty = False
        self._provider_dirty = False
        self._current_profile_label = None
        self._reload_profile_options()
        option = None
        for label, candidate in self._profile_options.items():
            if candidate.slug == slug and candidate.profile is not None:
                option = candidate
                break
        if option is not None:
            self._activate_option(option)
        self.set_status(
            f"Imported profile '{profile.name}' from {source_path.name} into the profile store.",
            "ok",
        )

    # -- provider form -------------------------------------------------------

    def _mark_dirty(self) -> None:
        self._provider_dirty = True
        self._profile_dirty = True

    def _on_show_key_toggle(self) -> None:
        self.api_key_entry.set_show(bool(self.show_key_var.get()))

    def _on_field_change(self, field: str) -> None:
        if self._suppress:
            return
        self._mark_dirty()
        if field == "pid":
            self._sync_default_combo()

    def _draft_pid(self) -> str:
        return self.pid_var.get().strip()

    # -- headers editor ------------------------------------------------------

    def _update_headers_empty(self) -> None:
        if self._header_rows:
            self.headers_empty_label.grid_remove()
        else:
            self.headers_empty_label.grid()

    def _add_header_row(self, key: str = "", value: str = "", *, mark: bool = True) -> None:
        frame = Frame(self.headers_host, fg=COLORS["panel"])
        frame.grid_columnconfigure(0, weight=2, uniform="hdr")
        frame.grid_columnconfigure(1, weight=3, uniform="hdr")
        key_var = self._var_str(key)
        value_var = self._var_str(value)
        key_entry = Entry(frame, textvariable=key_var, placeholder="Header name")
        key_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6), pady=2)
        value_entry = Entry(frame, textvariable=value_var, placeholder="Value")
        value_entry.grid(row=0, column=1, sticky="ew", padx=(0, 6), pady=2)
        row: dict[str, Any] = {"frame": frame, "key_var": key_var, "value_var": value_var}

        def on_change(*_args: Any) -> None:
            if not self._suppress:
                self._mark_dirty()

        key_var.trace_add("write", on_change)
        value_var.trace_add("write", on_change)
        Button(
            frame, "✕", lambda: self._remove_header_row(row), style="ghost", small=True, width=30
        ).grid(row=0, column=2, sticky="e")
        self._header_rows.append(row)
        frame.grid(row=len(self._header_rows), column=0, sticky="ew")
        self._update_headers_empty()
        if mark:
            self._mark_dirty()

    def _remove_header_row(self, row: dict[str, Any]) -> None:
        if row not in self._header_rows:
            return
        self._header_rows.remove(row)
        row["frame"].destroy()
        for index, other in enumerate(self._header_rows, start=1):
            other["frame"].grid_configure(row=index)
        self._update_headers_empty()
        if not self._suppress:
            self._mark_dirty()

    def _clear_header_rows(self) -> None:
        for row in list(self._header_rows):
            row["frame"].destroy()
        self._header_rows.clear()
        self._update_headers_empty()

    def _collect_headers(self) -> tuple[dict[str, str] | None, str | None]:
        headers: dict[str, str] = {}
        seen: set[str] = set()
        for row in self._header_rows:
            key = row["key_var"].get().strip()
            value = row["value_var"].get().strip()
            if not key and not value:
                continue
            if not key:
                return None, "Header name cannot be empty."
            if not value:
                return None, f"Header {key!r} has no value."
            lowered = key.lower()
            if lowered in seen:
                return None, f"Duplicate header {key!r}."
            seen.add(lowered)
            headers[key] = value
        return headers, None

    def _on_add_header(self) -> None:
        self._add_header_row()

    def _on_ua_preset(self) -> None:
        version = self.opencode_version
        if not version:
            self.set_status(
                "Could not detect the opencode version (is `opencode` on PATH?). Add the header manually.",
                "error",
            )
            return
        value = f"opencode/{version}"
        for row in self._header_rows:
            if row["key_var"].get().strip().lower() == "user-agent":
                self._suppress = True
                row["key_var"].set("User-Agent")
                row["value_var"].set(value)
                self._suppress = False
                self._mark_dirty()
                self.set_status(f"Set User-Agent header to {value}.", "ok")
                return
        self._add_header_row("User-Agent", value)
        self.set_status(f"Added User-Agent header: {value}.", "ok")

    # -- provider selector and draft ----------------------------------------

    def _set_provider_combo(self, label: str) -> None:
        if self.profile is None:
            return
        labels = list(self.profile.providers.keys()) + [NEW_PROVIDER_LABEL]
        self._current_provider_label = label
        self._suppress = True
        self.provider_combo.set_values(labels)
        self.provider_combo.set(label)
        self._suppress = False

    def _reset_provider_selector_for_profile(self) -> None:
        if self.profile is None:
            return
        first_pid = next(iter(self.profile.providers), None)
        self._set_provider_combo(first_pid or NEW_PROVIDER_LABEL)

    def _confirm_discard_provider(self) -> bool:
        if not self._provider_dirty:
            return True
        return self._confirm(
            "Discard provider changes?",
            "The provider form has unsaved changes. Discard them?",
            confirm_text="Discard",
            confirm_style="danger",
        )

    def _on_provider_selected(self, label: str) -> None:
        if self._suppress or not label or label == self._current_provider_label:
            return
        if not self._confirm_discard_provider():
            self._set_provider_combo(self._current_provider_label)
            return
        self._current_provider_label = label
        if label == NEW_PROVIDER_LABEL:
            self._load_draft(None)
            self.set_status("New provider: fill in the details, fetch models, then Save Provider.", "info")
        else:
            self._load_draft(label)
            self.set_status(f"Editing provider '{label}'.", "info")

    def _load_draft(self, pid: str | None) -> None:
        self._form_epoch += 1
        self._probe_reports = {}
        self._fetched_models = []
        self._editing_model = None
        self._default_dirty = False
        provider = None
        if self.profile is not None and pid:
            provider = self.profile.providers.get(pid)
        self._suppress = True
        try:
            self._clear_header_rows()
            if provider is not None:
                self._draft_original_pid = pid
                self.pid_var.set(pid or "")
                self.name_var.set(provider.name)
                self.base_url_var.set(provider.base_url)
                self.api_key_var.set(provider.api_key)
                self.package_var.set(package_label(provider.package) or ALLOWED_PACKAGES[0][0])
                self._draft_models = copy.deepcopy(provider.models)
                for key, value in provider.headers.items():
                    self._add_header_row(key, value, mark=False)
                self.fetch_info_label.set_text(
                    f"{len(self._draft_models)} saved model(s) for this provider."
                )
            else:
                self._draft_original_pid = None
                self.pid_var.set("")
                self.name_var.set("")
                self.base_url_var.set("")
                self.api_key_var.set("")
                self.package_var.set(ALLOWED_PACKAGES[0][0])
                self._draft_models = {}
                self.fetch_info_label.set_text("Fetch models to populate the picker.")
            self.show_key_var.set(False)
            self.edit_name_var.set("")
            self.edit_limit_var.set(str(DEFAULT_OUTPUT_LIMIT))
            if self.search_var.get():
                self.search_var.set("")
            self._pending_default_ref = self.profile.model or None if self.profile is not None else None
        finally:
            self._suppress = False
        self.api_key_entry.set_show(False)
        self._update_headers_empty()
        self._set_edit_controls_enabled(False)
        self._sync_default_combo()
        if (
            self.profile is not None
            and self._pending_default_ref
            and self._pending_default_ref != self.profile.model
        ):
            # The stored default model is missing or stale; committing will fix it.
            self._default_dirty = True
        self._rebuild_model_rows()
        self._provider_dirty = False

    def _available_model_refs(self) -> list[str]:
        refs: list[str] = []
        orig = self._draft_original_pid
        if self.profile is not None:
            for provider_id, provider in self.profile.providers.items():
                if provider_id == orig:
                    continue
                for model_id in provider.models:
                    refs.append(f"{provider_id}/{model_id}")
        effective_pid = self._draft_pid() or orig
        if effective_pid:
            for model_id in self._draft_models:
                ref = f"{effective_pid}/{model_id}"
                if ref not in refs:
                    refs.append(ref)
        return refs

    def _sync_default_combo(self) -> None:
        refs = self._available_model_refs()
        current = self._pending_default_ref
        if current not in refs:
            profile_model = self.profile.model if self.profile is not None else ""
            current = profile_model if profile_model in refs else None
        if current is None and refs:
            current = refs[0]
        self._pending_default_ref = current
        self._suppress = True
        try:
            self.default_combo.set_values(refs or [NO_DEFAULT_LABEL])
            self.default_combo.set(current or NO_DEFAULT_LABEL)
        finally:
            self._suppress = False

    def _on_default_selected(self, value: str) -> None:
        if self._suppress or not value or value == NO_DEFAULT_LABEL:
            return
        if value not in self._available_model_refs():
            return
        self._pending_default_ref = value
        self._default_dirty = True
        self._profile_dirty = True

    def _apply_pending_default(self) -> None:
        if self.profile is None:
            return
        refs = self._available_model_refs()
        chosen = self._pending_default_ref
        if chosen not in refs:
            chosen = self.profile.model if self.profile.model in refs else (refs[0] if refs else None)
        self._pending_default_ref = chosen
        self.profile.model = chosen or ""
        self._default_dirty = False
        self._sync_default_combo()

    def _form_error(self, message: str) -> bool:
        self.set_status(message, "error")
        return False

    def _commit_provider_draft(self, *, show_status: bool = True) -> bool:
        """Validate the form and store the draft provider in ``self.profile``."""
        if self.profile is None:
            return False
        if not self._provider_dirty:
            if self._default_dirty:
                self._apply_pending_default()
                self._profile_dirty = True
                if show_status:
                    self.set_status(
                        f"Default model set to '{self.profile.model}'.", "ok"
                    )
            return True

        pid = self.pid_var.get().strip()
        if not pid:
            return self._form_error("Provider ID is required.")
        if "/" in pid or any(ch.isspace() for ch in pid):
            return self._form_error("Provider ID cannot contain spaces or '/'.")
        name = self.name_var.get().strip() or pid
        raw_base_url = self.base_url_var.get().strip()
        if not raw_base_url:
            return self._form_error("Base URL is required.")
        try:
            base_url = _lazy_discovery().normalize_base_url(raw_base_url)
        except Exception as exc:
            return self._form_error(str(exc))
        api_key = self.api_key_var.get().strip()
        if not api_key:
            return self._form_error("API Key is required.")
        package = package_from_label(self.package_var.get())
        if package is None:
            return self._form_error("Choose a valid Package from the dropdown.")
        headers, header_error = self._collect_headers()
        if header_error is not None or headers is None:
            return self._form_error(header_error or "Invalid custom headers.")

        orig = self._draft_original_pid
        if pid != orig and pid in self.profile.providers:
            return self._form_error(f"Provider ID {pid!r} already exists in this profile.")

        provider = ProviderConfig(
            name=name,
            package=package,
            base_url=base_url,
            api_key=api_key,
            models=copy.deepcopy(self._draft_models),
            headers=headers,
        )
        if orig is not None and orig in self.profile.providers:
            if orig == pid:
                self.profile.providers[pid] = provider
            else:
                renamed: dict[str, ProviderConfig] = {}
                for key, value in self.profile.providers.items():
                    if key == orig:
                        renamed[pid] = provider
                    else:
                        renamed[key] = value
                self.profile.providers = renamed
                if self.profile.model.startswith(orig + "/"):
                    rest = self.profile.model[len(orig) + 1 :]
                    self.profile.model = f"{pid}/{rest}" if rest in self._draft_models else ""
                self._pending_default_ref = self.profile.model or None
                self._sync_default_combo()
        else:
            self.profile.providers[pid] = provider

        self._suppress = True
        self.base_url_var.set(base_url)
        self.pid_var.set(pid)
        self.name_var.set(name)
        self._suppress = False

        self._draft_original_pid = pid
        self._provider_dirty = False
        self._profile_dirty = True
        self._set_provider_combo(pid)
        self._apply_pending_default()
        self._refresh_all_badges()
        self.fetch_info_label.set_text(
            f"{len(self._draft_models)} saved model(s) for this provider."
        )
        if show_status:
            if self._draft_models:
                self.set_status(
                    f"Provider '{pid}' saved in the profile ({len(self._draft_models)} model(s)).",
                    "ok",
                )
            else:
                self.set_status(
                    f"Provider '{pid}' saved in the profile, but it has no models yet — check or fetch some.",
                    "warn",
                )
        return True

    def _on_save_provider(self) -> None:
        self._commit_provider_draft(show_status=True)

    def _on_reset_provider(self) -> None:
        if not self._provider_dirty:
            self.set_status("No unsaved provider changes to reset.", "info")
            return
        original = self._draft_original_pid
        self._load_draft(original)
        self.set_status("Reverted the provider form.", "info")

    def _on_remove_provider(self) -> None:
        if self.profile is None:
            return
        orig = self._draft_original_pid
        if orig is None or orig not in self.profile.providers:
            if self._provider_dirty:
                self._load_draft(None)
                self.set_status("Cleared the new provider form.", "info")
            else:
                self.set_status("This provider is not saved in the profile yet.", "warn")
            return
        name = self.profile.providers[orig].name
        if not self._confirm(
            "Remove provider?",
            f"Remove provider '{orig}' ({name}) and its {len(self.profile.providers[orig].models)} model(s) from this profile?",
            confirm_text="Remove",
            confirm_style="danger",
        ):
            return
        del self.profile.providers[orig]
        if self.profile.model.startswith(orig + "/"):
            self.profile.model = ""
        self._pending_default_ref = None
        self._default_dirty = False
        self._profile_dirty = True
        self._provider_dirty = False
        self._set_provider_combo(next(iter(self.profile.providers), None) or NEW_PROVIDER_LABEL)
        pid = self._current_provider_label
        self._load_draft(None if pid == NEW_PROVIDER_LABEL else pid)
        self.set_status(f"Removed provider '{orig}' from the profile.", "ok")

    # -- fetch models --------------------------------------------------------

    def _on_fetch_models(self) -> None:
        if self.profile is None:
            return
        base_url = self.base_url_var.get().strip()
        if not base_url:
            self.set_status("Enter a Base URL before fetching models.", "error")
            return
        api_key = self.api_key_var.get().strip()
        if not api_key:
            self.set_status("Enter an API Key before fetching models.", "error")
            return
        headers, header_error = self._collect_headers()
        if header_error is not None or headers is None:
            self.set_status(header_error or "Invalid custom headers.", "error")
            return
        epoch = self._form_epoch

        def work() -> Any:
            return _lazy_discovery().discover_models(
                base_url, api_key, headers=headers, timeout=DISCOVERY_TIMEOUT
            )

        def done(result: Any) -> None:
            if epoch != self._form_epoch:
                self.set_status(
                    f"Fetched {len(result.models)} model(s), but the provider changed — result ignored.",
                    "warn",
                )
                return
            resolved = result.base_url
            changed = resolved != self.base_url_var.get().strip()
            if changed:
                self._suppress = True
                self.base_url_var.set(resolved)
                self._suppress = False
                self._mark_dirty()
            self._fetched_models = list(result.models)
            self._rebuild_model_rows()
            self.fetch_info_label.set_text(
                f"{len(result.models)} model(s) from {result.models_url}"
            )
            if result.models:
                note = f" Base URL set to {resolved}." if changed else ""
                self.set_status(
                    f"Fetched {len(result.models)} model(s) from {result.models_url}.{note}",
                    "ok",
                )
            else:
                self.set_status(f"Endpoint {result.models_url} returned no models.", "warn")

        def fail(exc: BaseException) -> None:
            if epoch == self._form_epoch:
                self.fetch_info_label.set_text("Model fetch failed.")
            self.set_status(str(exc), "error")

        self.fetch_info_label.set_text("Fetching models…")
        self._run_worker(
            work, done, on_error=fail, start_message=f"Fetching models from {base_url}…"
        )

    # -- model picker --------------------------------------------------------

    def _candidate_models(self) -> list[str]:
        return sorted(
            set(self._draft_models) | set(self._fetched_models), key=str.casefold
        )

    def _on_search_changed(self) -> None:
        if self._suppress:
            return
        if self._search_job is not None:
            try:
                self.root.after_cancel(self._search_job)
            except Exception:
                pass
        self._search_job = self.root.after(180, self._run_pending_search)

    def _run_pending_search(self) -> None:
        self._search_job = None
        if not self._closed:
            self._rebuild_model_rows()

    def _model_row_text(self, model_id: str) -> str:
        config = self._draft_models.get(model_id)
        if config is None:
            return model_id
        parts = [model_id]
        if config.name and config.name != model_id:
            parts.append(config.name)
        if config.output_limit is not None:
            parts.append(f"limit.output {config.output_limit}")
        return "  ·  ".join(parts)

    def _rebuild_model_rows(self) -> None:
        for row in self._rows.values():
            row["frame"].destroy()
        self._rows = {}
        if self._empty_label is not None:
            self._empty_label.destroy()
            self._empty_label = None

        candidates = self._candidate_models()
        self._candidate_ids = candidates
        query = self.search_var.get().strip().casefold()
        if query:
            matching = [
                mid
                for mid in candidates
                if query in mid.casefold()
                or query in self._draft_models.get(mid, ModelConfig(name="")).name.casefold()
            ]
        else:
            matching = list(candidates)

        host = self.rows_host
        if not candidates:
            self._empty_label = Label(
                host,
                "No models yet. Enter provider details above and click Fetch Models — "
                "saved models also appear here.",
                style="muted",
                wraplength=800,
            )
            self._empty_label.grid(row=0, column=0, sticky="w", padx=8, pady=8)
        elif not matching:
            self._empty_label = Label(
                host, f"No models match “{self.search_var.get().strip()}”.", style="muted"
            )
            self._empty_label.grid(row=0, column=0, sticky="w", padx=8, pady=8)
        else:
            shown = matching[:MAX_VISIBLE_MODELS]
            for index, model_id in enumerate(shown):
                row_frame = Frame(host, fg=COLORS["panel"])
                row_frame.grid(row=index, column=0, sticky="ew", padx=2, pady=1)
                row_frame.grid_columnconfigure(0, weight=1)
                var = self._var_bool(model_id in self._draft_models)
                check = CheckBox(
                    row_frame,
                    text=self._model_row_text(model_id),
                    variable=var,
                    command=lambda m=model_id: self._on_toggle_model(m),
                )
                check.grid(row=0, column=0, sticky="w", padx=(8, 6), pady=3)
                badge = Label(row_frame, "", style="badge_muted", anchor="e")
                badge.grid(row=0, column=1, sticky="e", padx=(6, 6), pady=3)
                use_btn = Button(
                    row_frame,
                    "Use package",
                    lambda m=model_id: self._apply_recommended_package(m),
                    style="primary",
                    small=True,
                )
                use_btn.grid(row=0, column=2, sticky="e", padx=(0, 4), pady=2)
                use_btn.grid_remove()
                edit_btn = Button(
                    row_frame,
                    "Edit",
                    lambda m=model_id: self._begin_edit_model(m),
                    style="ghost",
                    small=True,
                )
                edit_btn.grid(row=0, column=3, sticky="e", padx=(0, 6), pady=2)
                self._rows[model_id] = {
                    "frame": row_frame,
                    "var": var,
                    "check": check,
                    "badge": badge,
                    "use": use_btn,
                    "edit": edit_btn,
                }
            if len(matching) > len(shown):
                self._empty_label = Label(
                    host,
                    f"Showing the first {len(shown)} of {len(matching)} matching models — "
                    "refine the search to narrow the list.",
                    style="small",
                    wraplength=800,
                )
                self._empty_label.grid(row=len(shown), column=0, sticky="w", padx=8, pady=6)
        self._refresh_all_badges()
        self._update_model_count()

    def _update_model_count(self) -> None:
        total = len(self._candidate_ids)
        selected = len(self._draft_models)
        shown = len(self._rows)
        text = f"{selected} selected · {total} available"
        if shown != total and self._candidate_ids:
            text += f" · {shown} shown"
        self.model_count_label.set_text(text)

    def _set_edit_controls_enabled(self, enabled: bool, hint: str | None = None) -> None:
        state = "normal" if enabled else "disabled"
        self.edit_name_entry.set_state(state)
        self.edit_limit_entry.set_state(state)
        self.edit_apply_button.set_state(state)
        self.edit_default_button.set_state(state)
        if not enabled:
            self.edit_model_label.set_text(
                hint or "Select a model and click Edit to change its name or output limit."
            )

    def _end_edit_model(self) -> None:
        self._editing_model = None
        self._suppress = True
        self.edit_name_var.set("")
        self.edit_limit_var.set(str(DEFAULT_OUTPUT_LIMIT))
        self._suppress = False
        self._set_edit_controls_enabled(False)

    def _begin_edit_model(self, model_id: str) -> None:
        self._editing_model = model_id
        if model_id not in self._draft_models:
            self._draft_models[model_id] = ModelConfig(
                name=model_id, output_limit=DEFAULT_OUTPUT_LIMIT
            )
            row = self._rows.get(model_id)
            if row is not None:
                row["var"].set(True)
            self._mark_dirty()
            self._sync_default_combo()
            self._update_model_count()
        config = self._draft_models[model_id]
        self._suppress = True
        self.edit_name_var.set(config.name)
        limit = config.output_limit if config.output_limit is not None else DEFAULT_OUTPUT_LIMIT
        self.edit_limit_var.set(str(limit))
        self._suppress = False
        self._set_edit_controls_enabled(True)
        self.edit_model_label.set_text(f"Editing: {model_id}")

    def _on_apply_model_settings(self) -> None:
        model_id = self._editing_model
        if not model_id or model_id not in self._draft_models:
            self.set_status("Click Edit next to a model first.", "warn")
            return
        raw_limit = self.edit_limit_var.get().strip()
        if not raw_limit:
            limit = DEFAULT_OUTPUT_LIMIT
        elif not raw_limit.isdigit() or int(raw_limit) <= 0:
            self.set_status("limit.output must be a positive integer (default 16384).", "error")
            return
        else:
            limit = int(raw_limit)
        name = self.edit_name_var.get().strip() or model_id
        current = self._draft_models[model_id]
        if current.name == name and current.output_limit == limit:
            self.set_status(f"Model settings for '{model_id}' are unchanged.", "info")
            return
        self._draft_models[model_id] = ModelConfig(name=name, output_limit=limit)
        self._mark_dirty()
        self._rebuild_model_rows()
        self.edit_model_label.set_text(f"Editing: {model_id}")
        self.set_status(
            f"Updated '{model_id}': display name '{name}', limit.output {limit}.", "ok"
        )

    def _on_set_editing_as_default(self) -> None:
        model_id = self._editing_model
        if not model_id:
            self.set_status("Click Edit next to a model first.", "warn")
            return
        pid = self._draft_pid() or self._draft_original_pid
        if not pid:
            self.set_status("Enter a Provider ID first to set a default model.", "error")
            return
        if model_id not in self._draft_models:
            self._begin_edit_model(model_id)
        ref = f"{pid}/{model_id}"
        self._pending_default_ref = ref
        self._default_dirty = True
        self._profile_dirty = True
        self._sync_default_combo()
        self.set_status(f"Default model set to '{ref}' (applied when you save).", "ok")

    def _on_toggle_model(self, model_id: str) -> None:
        row = self._rows.get(model_id)
        if row is None:
            return
        checked = bool(row["var"].get())
        if checked:
            if model_id not in self._draft_models:
                self._draft_models[model_id] = ModelConfig(
                    name=model_id, output_limit=DEFAULT_OUTPUT_LIMIT
                )
                self._mark_dirty()
        else:
            if model_id in self._draft_models:
                del self._draft_models[model_id]
                self._mark_dirty()
                if self._editing_model == model_id:
                    self._end_edit_model()
        self._sync_default_combo()
        self._update_model_count()

    def _on_select_all(self) -> None:
        ids = list(self._rows.keys())
        if not ids:
            self.set_status("No models are shown to select — fetch models first.", "warn")
            return
        changed = False
        for model_id in ids:
            if model_id not in self._draft_models:
                self._draft_models[model_id] = ModelConfig(
                    name=model_id, output_limit=DEFAULT_OUTPUT_LIMIT
                )
                changed = True
            self._rows[model_id]["var"].set(True)
        if changed:
            self._mark_dirty()
        self._sync_default_combo()
        self._update_model_count()

    def _on_clear_models(self) -> None:
        ids = list(self._rows.keys())
        removed = 0
        for model_id in ids:
            if model_id in self._draft_models:
                del self._draft_models[model_id]
                removed += 1
            self._rows[model_id]["var"].set(False)
        if self._editing_model in ids and self._editing_model not in self._draft_models:
            self._end_edit_model()
        if removed:
            self._mark_dirty()
            self._sync_default_combo()
            self._update_model_count()
            self.set_status(f"Cleared {removed} selected model(s).", "info")

    # -- probe badges --------------------------------------------------------

    def _current_package(self) -> str | None:
        return package_from_label(self.package_var.get())

    def _refresh_row_badge(self, model_id: str) -> None:
        row = self._rows.get(model_id)
        if row is None:
            return
        report = self._probe_reports.get(model_id)
        if report is None:
            row["badge"].set_text("")
            row["badge"].set_style("badge_muted")
            row["use"].grid_remove()
            return
        text, tone = format_probe_badge(report)
        row["badge"].set_text(text)
        row["badge"].set_style(f"badge_{tone}")
        recommended = getattr(report, "recommended_package", None)
        if recommended and recommended != self._current_package():
            row["use"].set_text(f"Use {package_label(recommended)}")
            row["use"].grid()
        else:
            row["use"].grid_remove()

    def _refresh_all_badges(self) -> None:
        for model_id in list(self._rows):
            self._refresh_row_badge(model_id)

    def _apply_recommended_package(self, model_id: str) -> None:
        report = self._probe_reports.get(model_id)
        if report is None:
            return
        package = getattr(report, "recommended_package", None)
        if not package:
            return
        label = package_label(package)
        if self.package_var.get() == label:
            self.set_status(f"Package is already '{label}'.", "info")
        else:
            self.package_var.set(label)  # trace marks the form dirty
            self.set_status(
                f"Package switched to '{label}' (recommended by {model_id}). Save the provider or apply to keep it.",
                "ok",
            )
        self._refresh_all_badges()

    def _on_probe_selected(self) -> None:
        if self.profile is None:
            return
        selected = list(self._draft_models.keys())
        if not selected:
            self.set_status("Check at least one model before probing.", "warn")
            return
        base_url = self.base_url_var.get().strip()
        if not base_url:
            self.set_status("Enter a Base URL before probing.", "error")
            return
        api_key = self.api_key_var.get().strip()
        if not api_key:
            self.set_status("Enter an API Key before probing.", "error")
            return
        headers, header_error = self._collect_headers()
        if header_error is not None or headers is None:
            self.set_status(header_error or "Invalid custom headers.", "error")
            return
        pid = self._draft_pid() or self._draft_original_pid or "provider"
        name = self.name_var.get().strip() or pid
        package = self._current_package() or PACKAGE_OPENAI_COMPATIBLE
        models = {mid: copy.deepcopy(self._draft_models[mid]) for mid in selected}
        epoch = self._form_epoch

        def work() -> Any:
            discovery = _lazy_discovery()
            probe_profile = Profile(
                name="probe",
                model=f"{pid}/{selected[0]}",
                providers={
                    pid: ProviderConfig(
                        name=name,
                        package=package,
                        base_url=base_url,
                        api_key=api_key,
                        models=models,
                        headers=headers,
                    )
                },
            )
            return discovery.probe_profile(probe_profile, timeout=PROBE_TIMEOUT, parallel=True)

        def done(reports: list[Any]) -> None:
            if epoch != self._form_epoch:
                self.set_status(
                    "Probe finished, but the provider changed — results were ignored.", "warn"
                )
                return
            self._probe_reports = {report.model_id: report for report in reports}
            self._refresh_all_badges()
            ok_count = sum(1 for report in reports if report.ok)
            if ok_count:
                self.set_status(
                    f"Probed {len(reports)} model(s): {ok_count} OK. Badges show status, TTFT and "
                    "recommended package — click 'Use …' to switch the provider package.",
                    "ok",
                )
            else:
                self.set_status(
                    f"Probed {len(reports)} model(s): none returned a content token. "
                    "Check the status badges next to each model.",
                    "error",
                )

        def fail(exc: BaseException) -> None:
            self.set_status(f"Probe failed: {exc}", "error")

        self._run_worker(
            work, done, on_error=fail, start_message=f"Probing {len(selected)} model(s)…"
        )

    # -- preview, apply, reload, restore ------------------------------------

    def _secrets_for_masking(self, plan: ApplyPlan | None = None) -> list[str]:
        secrets: list[str] = []

        def add(value: Any) -> None:
            if isinstance(value, str) and value and value not in secrets:
                secrets.append(value)

        if self.profile is not None:
            for provider in self.profile.providers.values():
                add(provider.api_key)
        add(self.api_key_var.get().strip())
        if plan is not None:
            for secret in self._config_secrets(plan.before) + self._config_secrets(plan.after):
                add(secret)
        return secrets

    def _prepare_profile_for_apply(self, *, show_dialog: bool = True) -> bool:
        if self.profile is None:
            return False
        if not self._commit_provider_draft(show_status=False):
            message = self._status_text
            if show_dialog:
                self._show_message("Cannot apply", message, "error")
            return False
        errors = self.profile.validation_errors()
        if errors:
            summary = "Cannot apply: " + "; ".join(errors)
            self.set_status(summary, "error")
            if show_dialog:
                detail = "Please fix the following before applying:\n\n• " + "\n• ".join(errors)
                self._show_message("Cannot apply profile", detail, "error")
            return False
        if self._target_path() is None:
            message = "Choose a project folder first (Target → Project Local)."
            self.set_status(message, "error")
            if show_dialog:
                self._show_message("No project folder selected", message, "error")
            return False
        return True

    def _on_preview_diff(self) -> None:
        if not self._prepare_profile_for_apply(show_dialog=True):
            return
        target = self._target_path()
        assert target is not None
        assert self.profile is not None
        try:
            plan = plan_apply(target, self.profile)
        except ConfigReadError as exc:
            self.set_status(f"Cannot preview diff: {exc}", "error")
            self._offer_restore_corrupt_target(target, str(exc))
            return
        except (ConfigError, ProfileValidationError) as exc:
            self.set_status(f"Cannot preview diff: {exc}", "error")
            self._show_message("Cannot preview diff", str(exc), "error")
            return
        self._show_preview_modal(plan)

    def _show_preview_modal(self, plan: ApplyPlan) -> None:
        win, body = self._dialog("Preview Diff", 980, 680)
        win.resizable(True, True)
        state = {"apply": False}

        def close() -> None:
            try:
                win.grab_release()
            except Exception:
                pass
            win.destroy()

        def apply_now() -> None:
            state["apply"] = True
            close()

        Label(body, f"Target: {plan.target}", style="subheading", wraplength=920).pack(
            anchor="w", padx=20, pady=(16, 2)
        )
        Label(
            body,
            "API keys are masked in this preview. Save & Apply writes exactly this result.",
            style="muted",
        ).pack(anchor="w", padx=20, pady=(0, 8))
        text_area = TextArea(body, height=460, readonly=True, mono=True)
        text_area.pack(fill="both", expand=True, padx=20, pady=(0, 8))
        if plan.has_changes:
            preview_text = mask_diff(plan.diff, self._secrets_for_masking(plan))
        else:
            preview_text = (
                "No changes — the target config already matches this profile.\n"
                "Saving will still store the profile in the profile store."
            )
        text_area.set_text(preview_text)
        buttons = Frame(body, fg=COLORS["bg"])
        buttons.pack(anchor="e", padx=20, pady=(0, 14))
        Button(buttons, "Close", close, style="secondary").pack(side="left", padx=(0, 8))
        Button(buttons, "Save & Apply", apply_now, style="success").pack(side="left")
        win.bind("<Escape>", lambda _e: close())
        self._present_dialog(win)
        self.root.wait_window(win)
        if state["apply"]:
            self._on_save_and_apply()

    def _on_save_and_apply(self) -> None:
        if not self._prepare_profile_for_apply(show_dialog=True):
            return
        self._start_apply(save_profile=True)

    def _on_switch_apply(self) -> None:
        if self.profile is None:
            return
        if not self._prepare_profile_for_apply(show_dialog=True):
            return
        target = self._target_path()
        assert target is not None
        if not self._confirm(
            "Apply profile to target?",
            f"Apply profile '{self.profile.name}' to:\n{self._short_path(target)}\n\n"
            "Existing unrelated settings are preserved. Providers from this profile are "
            "merged and the default model is set to "
            f"'{self.profile.model}'.",
            confirm_text="Apply",
        ):
            return
        self._start_apply(save_profile=False)

    def _start_apply(self, *, save_profile: bool) -> None:
        target = self._target_path()
        if target is None or self.profile is None:
            return
        if self._closed:
            return
        try:
            snapshot = copy.deepcopy(self.profile)
        except Exception:
            snapshot = self.profile
        do_reload = bool(self.reload_var.get())
        profile_name = snapshot.name

        def work() -> dict[str, Any]:
            plan = plan_apply(target, snapshot)
            saved_path: Path | None = None
            if save_profile:
                saved_path = self.store.save(snapshot)
            apply_result = apply_plan(plan)
            reload_result = None
            if do_reload:
                reload_result = _lazy_discovery().run_opencode_reload(timeout=RELOAD_TIMEOUT)
            return {
                "saved_path": saved_path,
                "apply": apply_result,
                "reload": reload_result,
                "do_reload": do_reload,
            }

        def done(payload: dict[str, Any]) -> None:
            apply_result: ApplyResult = payload["apply"]
            reload_result = payload["reload"]
            saved_path: Path | None = payload["saved_path"]
            parts: list[str] = []
            if save_profile:
                try:
                    self.loaded_slug = slugify_profile_name(profile_name)
                except ProfileStorageError:
                    pass
                self._current_profile_label = None
                self._profile_dirty = False
                self._provider_dirty = False
                self._default_dirty = False
                self._reload_profile_options()
                if self._current_profile_label is not None:
                    self._suppress = True
                    self.profile_combo.set(self._current_profile_label)
                    self._suppress = False

            short_target = self._short_path(apply_result.target)
            if apply_result.changed:
                parts.append(f"Applied profile '{profile_name}' to {short_target}.")
                if apply_result.backup_path is not None:
                    parts.append(f"Backup: {apply_result.backup_path.name}.")
            else:
                parts.append(
                    f"No config changes — {short_target} already matches '{profile_name}'."
                )
            if saved_path is not None:
                parts.append(f"Profile saved to {saved_path.name}.")

            tone = "ok"
            if reload_result is not None:
                if reload_result.ok:
                    parts.append("opencode reload: ok.")
                else:
                    tone = "error"
                    detail = (
                        reload_result.error
                        or (reload_result.stderr or "").strip()
                        or (reload_result.stdout or "").strip()
                        or "see opencode output"
                    )
                    detail = detail.splitlines()[-1] if detail else "see opencode output"
                    parts.append(
                        f"opencode reload failed (exit {reload_result.exit_code}): {detail}"
                    )
            self.set_status(" ".join(parts), tone)
            self._legacy_dismissed_for = None
            self._corrupt_warned.discard(str(target))
            self._refresh_legacy_banner()

        def fail(exc: BaseException) -> None:
            self.set_status(f"Save & Apply failed: {exc}", "error")
            if isinstance(exc, ConfigReadError):
                self._offer_restore_corrupt_target(target, str(exc))
                return
            self._show_message("Save & Apply failed", str(exc), "error")

        message = (
            "Saving profile and applying to the target config…"
            if save_profile
            else "Applying the current profile to the target config…"
        )
        self._run_worker(work, done, on_error=fail, start_message=message)

    def _on_restore_backup(self) -> None:
        target = self._target_path()
        if target is None:
            message = "Choose a project folder first (Target → Project Local)."
            self.set_status(message, "error")
            self._show_message("No project folder selected", message, "error")
            return
        backups = list_backups(target, limit=MAX_RECENT_BACKUPS)
        self._show_backups_modal(target, backups)

    def _show_backups_modal(self, target: Path, backups: list[BackupInfo]) -> None:
        win, body = self._dialog("Restore Backup", 780, 580)
        win.resizable(True, True)
        state: dict[str, Path | None] = {"backup": None}

        def close() -> None:
            try:
                win.grab_release()
            except Exception:
                pass
            win.destroy()

        def choose(path: Path) -> None:
            state["backup"] = path
            close()

        Label(body, "Restore Backup", style="heading").pack(anchor="w", padx=20, pady=(16, 2))
        Label(body, f"Target: {target}", style="path", wraplength=720).pack(
            anchor="w", padx=20, pady=(0, 4)
        )
        Label(
            body,
            "Recent backups are listed newest first. Restoring backs up the current file "
            "first (when it differs), then writes the chosen backup atomically with 0600 "
            "permissions.",
            style="muted",
            wraplength=720,
            justify="left",
        ).pack(anchor="w", padx=20, pady=(0, 8))

        scroll = Scrollable(body, height=340)
        scroll.pack(fill="both", expand=True, padx=20, pady=(0, 8))
        host = scroll.body
        host.grid_columnconfigure(0, weight=1)
        if not backups:
            Label(
                host,
                f"No backups found for {target.name} next to {self._short_path(target.parent)} yet.",
                style="muted",
                wraplength=680,
            ).grid(row=0, column=0, sticky="w", padx=8, pady=10)
        else:
            for index, info in enumerate(backups):
                item = Frame(host, fg=COLORS["panel2"])
                item.grid(row=index, column=0, sticky="ew", padx=4, pady=3)
                item.grid_columnconfigure(0, weight=1)
                Label(item, info.name, style="body").grid(
                    row=0, column=0, sticky="w", padx=(10, 8), pady=(6, 0)
                )
                Label(item, info.meta_text, style="small").grid(
                    row=1, column=0, sticky="w", padx=(10, 8), pady=(0, 6)
                )
                Button(
                    item,
                    "Restore",
                    lambda p=info.path: choose(p),
                    style="secondary",
                    small=True,
                ).grid(row=0, column=1, rowspan=2, padx=10, pady=8)

        buttons = Frame(body, fg=COLORS["bg"])
        buttons.pack(anchor="e", padx=20, pady=(0, 14))
        Button(buttons, "Close", close, style="secondary").pack(side="left")
        win.bind("<Escape>", lambda _e: close())
        self._present_dialog(win)
        self.root.wait_window(win)

        backup = state["backup"]
        if backup is None:
            return
        short_target = self._short_path(target)
        if not self._confirm(
            "Restore this backup?",
            f"Replace {short_target} with {backup.name}?\n\n"
            "The current file is backed up first if it differs from the chosen backup.",
            confirm_text="Restore",
        ):
            return
        self._run_restore(target, backup)

    def _run_restore(
        self,
        target: Path,
        backup: Path,
        *,
        on_done: Callable[[RestoreResult], None] | None = None,
    ) -> None:
        def work() -> RestoreResult:
            return restore_backup(target, backup)

        def done(result: RestoreResult) -> None:
            self._corrupt_warned.discard(str(target))
            self._legacy_dismissed_for = None
            self._refresh_legacy_banner()
            if on_done is not None:
                on_done(result)
            short_target = self._short_path(result.target)
            if not result.changed:
                self.set_status(
                    f"No changes — {short_target} already matches {result.restored_from.name}.",
                    "info",
                )
                return
            extra = ""
            if result.safety_backup is not None:
                extra = f" Previous file backed up as {result.safety_backup.name}."
            self.set_status(
                f"Restored {result.restored_from.name} → {short_target}.{extra}"
                " Reload OpenCode if it is running.",
                "ok",
            )

        def fail(exc: BaseException) -> None:
            self.set_status(f"Restore failed: {exc}", "error")
            self._show_message("Restore failed", str(exc), "error")

        self._run_worker(
            work, done, on_error=fail, start_message=f"Restoring {backup.name}…"
        )


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def launch(
    *,
    store: ProfileStore | None = None,
    detect_version: bool = True,
    opencode_version: str | None = None,
) -> None:
    """Create the main window and run Tk's event loop.

    Raises :class:`GuiUnavailableError` when Tk (or a display) is unavailable.
    """
    try:
        import tkinter as tk
        import tkinter.ttk  # noqa: F401  (ensures tk.ttk is available)
        import tkinter.filedialog  # noqa: F401
    except Exception as exc:
        raise GuiUnavailableError(
            "Tkinter is not available in this Python installation "
            f"({exc}). Install your distribution's Tk package (for example "
            "`tk` on Arch/CachyOS, python3-tk on Debian/Ubuntu, python3-tkinter on Fedora) "
            "and run the app with a Python that has Tk support."
        ) from exc

    ctk: Any = None
    try:
        import customtkinter as ctk  # type: ignore[no-redef]
    except Exception:
        ctk = None

    _init_toolkit(tk, ctk)
    try:
        root = ctk.CTk() if ctk is not None else tk.Tk()
    except Exception as exc:
        raise GuiUnavailableError(
            f"Could not open a GUI window ({type(exc).__name__}: {exc}). "
            "Make sure Tk's shared libraries are installed and an X11 or Wayland "
            "display is available (DISPLAY / WAYLAND_DISPLAY)."
        ) from exc

    try:
        App(
            root,
            store=store,
            opencode_version=opencode_version,
            detect_version=detect_version,
        )
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            root.destroy()
        except Exception:
            pass


def main(argv: Sequence[str] | None = None) -> int:
    """Console-script entry point for ``opencode-profiles`` / ``python -m``."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="opencode-profiles",
        description="Manage OpenCode v2 profiles, providers and models.",
    )
    parser.add_argument("--version", action="store_true", help="print the version and exit")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.version:
        from . import __version__

        print(__version__)
        return 0
    try:
        launch()
    except GuiUnavailableError as exc:
        print(f"opencode-profiles: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0
