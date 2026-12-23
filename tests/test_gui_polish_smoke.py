"""Tk smoke tests for final polish features: legacy migration dialog,
corrupted-target restore offer and sanitized export/import.

Skipped automatically when Tk is unavailable; uses only tmp dirs and never the
network or the real user config.
"""

from __future__ import annotations

import json
import os
import stat
import time

import pytest

try:
    import tkinter as tk
    import tkinter.filedialog  # noqa: F401
    import tkinter.ttk  # noqa: F401
except Exception as exc:  # Tk runtime library missing on this Python
    pytest.skip(f"Tkinter is not available: {exc}", allow_module_level=True)

from opencode_profiles import config_io, gui  # noqa: E402
from opencode_profiles.models import (  # noqa: E402
    PACKAGE_OPENAI_COMPATIBLE,
    ModelConfig,
    Profile,
    ProviderConfig,
)
from opencode_profiles.storage import API_KEY_PLACEHOLDER, ProfileStore  # noqa: E402

SECRET = "sk-test-placeholder-123456"


def _make_root():
    ctk = None
    try:
        import customtkinter as ctk
    except Exception:
        ctk = None
    if ctk is not None:
        try:
            gui._init_toolkit(tk, ctk)
            return ctk.CTk()
        except Exception:
            pass
    try:
        root = tk.Tk()
    except Exception as exc:  # no display available
        pytest.skip(f"Tk cannot open a window: {exc}")
    try:
        gui._init_toolkit(tk, None)
    except Exception as exc:  # e.g. no display for ttk.Style
        try:
            root.destroy()
        except Exception:
            pass
        pytest.skip(f"Tk cannot be initialized: {exc}")
    return root


def _wait(root, app, predicate, timeout=8.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        root.update()
        app.pump_events()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out; status={app._status_text!r}, busy={app._busy}")


def _make_app(root, tmp_path):
    app = gui.App(
        root,
        store=ProfileStore(root=tmp_path / "store"),
        opencode_version="2.5.1",
        detect_version=False,
    )
    app.reload_var.set(False)
    return app


def _select_project(app, project):
    app.project_dir_var.set(str(project))
    app.scope_var.set("project")
    app._on_target_change()
    if app._target_check_job is not None:
        try:
            app.root.after_cancel(app._target_check_job)
        except Exception:
            pass
        app._target_check_job = None


def _toplevels(root):
    found = []

    def walk(widget):
        try:
            if widget.winfo_class() == "Toplevel":
                found.append(widget)
                return
            children = widget.winfo_children()
        except Exception:
            return
        for child in children:
            walk(child)

    walk(root)
    return found


def _collect(widget, info):
    """Collect real Tk text values and CTk/Tk button text+invoke callables."""
    try:
        cls = widget.winfo_class()
    except Exception:
        return
    if cls == "Text":
        try:
            info["texts"].append(widget.get("1.0", "end"))
        except Exception:
            pass
    text = None
    try:
        text = widget.cget("text")
    except Exception:
        pass
    if isinstance(text, str) and text:
        if hasattr(widget, "invoke") and callable(widget.invoke):
            info["buttons"].append((text, widget))
        else:
            info["labels"].append(text)
    try:
        children = widget.winfo_children()
    except Exception:
        children = []
    for child in children:
        _collect(child, info)


def _interact_with_dialog(root, *, button_text, captured, attempts=80):
    """Click ``button_text`` in the next modal dialog and capture its contents."""
    remaining = {"n": attempts}

    def attempt():
        for top in _toplevels(root):
            info = {"texts": [], "labels": [], "buttons": []}
            _collect(top, info)
            captured["text"] = "\n".join(info["texts"] + info["labels"])
            for text, button in info["buttons"]:
                if text == button_text:
                    captured["button"] = text
                    try:
                        button.invoke()
                    except Exception as exc:
                        captured["invoke_error"] = repr(exc)
                    return
        remaining["n"] -= 1
        if remaining["n"] > 0:
            root.after(40, attempt)

    root.after(60, attempt)


def _legacy_config():
    return {
        "$schema": config_io.SCHEMA_URL,
        "provider": {
            "legacyai": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Legacy AI",
                "options": {
                    "baseURL": "https://legacy.test/v1",
                    "apiKey": SECRET,
                    "headers": {"X-Title": "opencode-profiles"},
                },
                "models": {"legacy/model-1": {"name": "Legacy Model 1"}},
            }
        },
        "providers": {},
        "model": "legacyai/legacy/model-1",
        "mcp": {"keep": {"type": "local"}},
    }


def test_legacy_banner_preview_and_selected_migration(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    target = project / "opencode.json"
    target.write_text(json.dumps(_legacy_config(), indent=2) + "\n")

    root = _make_root()
    app = None
    try:
        app = _make_app(root, tmp_path)
        _select_project(app, project)
        app._refresh_target_checks(show_dialog=False)
        root.update()

        assert [c.provider_id for c in app._legacy_candidates] == ["legacyai"]
        assert app.legacy_banner._w.winfo_manager() != ""
        banner_text = app.legacy_banner_label._w.cget("text")
        assert "legacyai" in banner_text
        assert SECRET not in banner_text

        captured = {}
        _interact_with_dialog(
            root, button_text="Migrate Selected", captured=captured
        )
        app._show_legacy_migration_modal(target)
        assert captured.get("button") == "Migrate Selected"
        assert "invoke_error" not in captured
        preview = captured.get("text", "")
        assert '"apiKey"' in preview
        assert "sk-t...3456" in preview
        assert SECRET not in preview
        assert "legacyai" in preview

        _wait(
            root,
            app,
            lambda: app._busy == 0 and app._status_text.startswith("Migrated"),
        )
        data = json.loads(target.read_text())
        v2 = data["providers"]["legacyai"]
        assert v2["package"] == PACKAGE_OPENAI_COMPATIBLE
        assert v2["settings"] == {"baseURL": "https://legacy.test/v1", "apiKey": SECRET}
        assert v2["headers"] == {"X-Title": "opencode-profiles"}
        assert "headers" not in v2["settings"]
        assert data["mcp"] == {"keep": {"type": "local"}}
        # Legacy section is never auto-deleted.
        assert data["provider"]["legacyai"]["npm"] == "@ai-sdk/openai-compatible"
        backups = gui.list_backups(target)
        assert backups and backups[0].name.startswith("opencode.json.bak-")
        assert stat.S_IMODE(backups[0].path.stat().st_mode) == 0o600

        # Once migrated (legacy kept on purpose), the banner is no longer shown.
        root.update()
        app._refresh_legacy_banner()
        root.update()
        assert app._legacy_candidates == []
        assert app.legacy_banner._w.winfo_manager() == ""
        assert SECRET not in app._status_text
    finally:
        if app is not None:
            app._on_close()
        else:
            try:
                root.destroy()
            except Exception:
                pass


def test_corrupted_target_dialog_offers_and_restores_latest_backup(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    target = project / "opencode.json"
    target.write_text('{"providers": {"broken": ')

    older = project / "opencode.json.bak-20260101-000001"
    older.write_text(json.dumps({"providers": {}, "older": True}) + "\n")
    os.utime(older, (1000, 1000))
    newer = project / "opencode.json.bak-20260102-000002"
    newer.write_text(json.dumps({"providers": {}, "newer": True}) + "\n")
    os.utime(newer, (2000, 2000))

    root = _make_root()
    app = None
    try:
        app = _make_app(root, tmp_path)
        _select_project(app, project)

        captured = {}
        _interact_with_dialog(
            root, button_text="Restore Latest Backup", captured=captured
        )
        app._refresh_target_checks(show_dialog=True)

        dialog_text = captured.get("text", "")
        assert captured.get("button") == "Restore Latest Backup"
        assert "not valid JSON" in dialog_text
        assert newer.name in dialog_text

        _wait(
            root,
            app,
            lambda: app._busy == 0 and "Restored" in app._status_text,
        )
        assert json.loads(target.read_text()) == {"providers": {}, "newer": True}
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
        safety = [
            p
            for p in gui.list_backups(target)
            if p.path.read_text() == '{"providers": {"broken": '
        ]
        assert safety, "corrupted file should be backed up before restore"
        assert str(target) not in app._corrupt_warned
        # Target is readable again and no longer triggers a restore dialog.
        app._refresh_target_checks(show_dialog=True)
        assert config_io.read_config(target) == {"providers": {}, "newer": True}
    finally:
        if app is not None:
            app._on_close()
        else:
            try:
                root.destroy()
            except Exception:
                pass


def test_export_and_import_buttons_use_sanitized_profiles(tmp_path, monkeypatch):
    root = _make_root()
    app = None
    try:
        app = _make_app(root, tmp_path)
        secret = "sk-test-placeholder-987654"
        profile = Profile(
            name="Work Setup",
            model="acme/gpt-x",
            providers={
                "acme": ProviderConfig(
                    name="Acme AI",
                    package=PACKAGE_OPENAI_COMPATIBLE,
                    base_url="https://api.acme.test/v1",
                    api_key=secret,
                    headers={"Authorization": f"Bearer {secret}"},
                    models={"gpt-x": ModelConfig(name="Acme GPT-X", output_limit=2048)},
                )
            },
        )
        app.profile = profile
        app.loaded_slug = None
        app._provider_dirty = False
        app._profile_dirty = False
        app._default_dirty = False

        out = tmp_path / "exported.json"
        monkeypatch.setattr(
            tk.filedialog, "asksaveasfilename", lambda **kwargs: str(out)
        )
        app._on_export_profile()
        assert out.exists()
        assert stat.S_IMODE(out.stat().st_mode) == 0o600
        exported_text = out.read_text()
        assert secret not in exported_text
        assert API_KEY_PLACEHOLDER in exported_text
        payload = json.loads(exported_text)
        assert payload["providers"]["acme"]["settings"]["apiKey"] == API_KEY_PLACEHOLDER
        assert payload["providers"]["acme"]["headers"]["Authorization"] == (
            f"Bearer {API_KEY_PLACEHOLDER}"
        )
        assert "Exported sanitized profile" in app._status_text
        assert secret not in app._status_text

        answers = iter(["sk-test-placeholder-123456", "Imported Setup"])
        asks = []

        def fake_ask_string(title, prompt, **kwargs):
            asks.append((title, prompt, kwargs))
            return next(answers)

        monkeypatch.setattr(app, "_ask_string", fake_ask_string)
        monkeypatch.setattr(
            tk.filedialog, "askopenfilename", lambda **kwargs: str(out)
        )
        app._profile_dirty = False
        app._provider_dirty = False
        app._on_import_profile()

        assert len(asks) == 2
        assert "acme" in asks[0][0] or "acme" in asks[0][1]
        stored = app.store.load("Imported Setup")
        provider = stored.providers["acme"]
        assert provider.api_key == "sk-test-placeholder-123456"
        assert provider.headers["Authorization"] == "Bearer sk-test-placeholder-123456"
        assert provider.models["gpt-x"].output_limit == 2048
        assert app.profile is not None and app.profile.name == "Imported Setup"
        assert "Imported profile 'Imported Setup'" in app._status_text
        assert "sk-test-placeholder-123456" not in app._status_text
    finally:
        if app is not None:
            app._on_close()
        else:
            try:
                root.destroy()
            except Exception:
                pass
