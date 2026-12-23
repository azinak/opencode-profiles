"""End-to-end GUI smoke test. Skipped automatically when Tk is unavailable.

Uses a temporary profile store and a temporary project target; it never touches
the real config or the network (discovery calls are monkeypatched).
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

from opencode_profiles import discovery, gui  # noqa: E402
from opencode_profiles.discovery import ModelProbeReport  # noqa: E402
from opencode_profiles.models import (  # noqa: E402
    PACKAGE_OPENAI_COMPATIBLE,
    PACKAGE_OPENAI_RESPONSES,
    ProbeResult,
)
from opencode_profiles.storage import ProfileStore  # noqa: E402

SECRET = "sk-test-placeholder-1234"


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


def test_gui_smoke_fetch_probe_apply(tmp_path, monkeypatch):
    def fake_discover(base_url, api_key, **kwargs):
        return discovery.ModelDiscoveryResult(
            base_url="https://api.river.ai/v1",
            models_url="https://api.river.ai/v1/models",
            models=["m-alpha", "m-beta"],
            status_code=200,
        )

    def fake_probe(profile, **kwargs):
        reports = []
        for provider_id, provider in profile.providers.items():
            for model_id in provider.models:
                chat = ProbeResult(
                    provider_id=provider_id,
                    model_id=model_id,
                    ok=False,
                    status="503_no_channel",
                    status_code=503,
                    latency_ms=12.0,
                    error="no channel available",
                    package=PACKAGE_OPENAI_COMPATIBLE,
                    protocol="chat_completions",
                )
                responses = ProbeResult(
                    provider_id=provider_id,
                    model_id=model_id,
                    ok=True,
                    status="ok",
                    status_code=200,
                    latency_ms=48.0,
                    ttft_ms=48.0,
                    package=PACKAGE_OPENAI_RESPONSES,
                    protocol="responses",
                )
                reports.append(
                    ModelProbeReport(
                        provider_id=provider_id,
                        model_id=model_id,
                        results={"chat_completions": chat, "responses": responses},
                    )
                )
        return reports

    monkeypatch.setattr(discovery, "discover_models", fake_discover)
    monkeypatch.setattr(discovery, "probe_profile", fake_probe)

    root = _make_root()
    app = None
    try:
        app = gui.App(
            root,
            store=ProfileStore(root=tmp_path / "store"),
            opencode_version="2.5.1",
            detect_version=False,
        )
        root.update_idletasks()
        root.update()
        app.reload_var.set(False)

        project = tmp_path / "project"
        project.mkdir()
        target = project / "opencode.json"
        target.write_text(
            json.dumps(
                {
                    "$schema": "https://opencode.ai/config.json",
                    "providers": {},
                    "mcp": {"keep": {"type": "local"}},
                }
            )
            + "\n"
        )
        os.chmod(target, 0o644)
        app.project_dir_var.set(str(project))
        app.scope_var.set("project")
        app._on_target_change()
        assert app._target_path() == target

        app.pid_var.set("river")
        app.name_var.set("River AI")
        app.base_url_var.set("https://api.river.ai")
        app.api_key_var.set(SECRET)
        app._on_ua_preset()
        assert [(r["key_var"].get(), r["value_var"].get()) for r in app._header_rows] == [
            ("User-Agent", "opencode/2.5.1")
        ]

        app._on_fetch_models()
        _wait(root, app, lambda: app._busy == 0 and len(app._rows) == 2)
        assert app.base_url_var.get() == "https://api.river.ai/v1"
        assert list(app._rows) == ["m-alpha", "m-beta"]

        app._on_select_all()
        root.update()
        assert list(app._draft_models) == ["m-alpha", "m-beta"]
        assert app._pending_default_ref == "river/m-alpha"

        app._on_probe_selected()
        _wait(root, app, lambda: app._busy == 0 and len(app._probe_reports) == 2)
        for row in app._rows.values():
            assert row["badge"]._w.cget("text") == "OK · 48 ms · openai/responses"
            assert row["use"]._w.winfo_manager() != ""

        app._apply_recommended_package("m-alpha")
        root.update()
        assert app.package_var.get() == "openai/responses"
        assert app._rows["m-alpha"]["use"]._w.winfo_manager() == ""
        app._on_save_provider()
        assert app.profile.validation_errors() == []

        app._on_save_and_apply()
        _wait(root, app, lambda: app._busy == 0 and app._status_text.startswith("Applied profile"))
        data = json.loads(target.read_text())
        assert data["model"] == "river/m-alpha"
        assert list(data["providers"]) == ["river"]
        provider = data["providers"]["river"]
        assert provider["package"] == PACKAGE_OPENAI_RESPONSES
        assert provider["headers"] == {"User-Agent": "opencode/2.5.1"}
        assert provider["settings"]["apiKey"] == SECRET
        assert data["mcp"] == {"keep": {"type": "local"}}
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
        names = [b.name for b in gui.list_backups(target)]
        assert len(names) == 1 and names[0].startswith("opencode.json.bak-")
        assert app.store.list_profiles() == ["default"]
        assert SECRET not in app._status_text

        # Restoring the pre-apply backup must be safe and keep a safety copy.
        backup = gui.list_backups(target)[0]
        result = gui.restore_backup(target, backup.path)
        assert result.changed is True
        assert result.safety_backup is not None
        assert json.loads(target.read_text())["providers"] == {}
    finally:
        if app is not None:
            app._on_close()
        else:
            try:
                root.destroy()
            except Exception:
                pass
