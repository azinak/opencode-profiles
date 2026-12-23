"""Tests for opencode_profiles.gui helpers, CLI and safe backup restore.

These tests do not need Tk or a display: importing ``opencode_profiles.gui``
must stay possible on Python builds without Tkinter.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from types import SimpleNamespace

import pytest

from opencode_profiles import gui
from opencode_profiles.config_io import ConfigError
from opencode_profiles.discovery import ModelProbeReport
from opencode_profiles.models import (
    PACKAGE_OPENAI_COMPATIBLE,
    PACKAGE_OPENAI_RESPONSES,
    ProbeResult,
)


def make_report(results: dict[str, ProbeResult]) -> ModelProbeReport:
    first = next(iter(results.values()))
    return ModelProbeReport(
        provider_id=first.provider_id, model_id=first.model_id or "m1", results=results
    )


def probe(protocol: str, status: str, *, ttft: float | None = None, package: str | None = None) -> ProbeResult:
    return ProbeResult(
        provider_id="p",
        model_id="m1",
        ok=status == "ok",
        status=status,
        ttft_ms=ttft,
        package=package,
        protocol=protocol,
    )


class TestPackageLabels:
    def test_round_trip(self):
        for label, package in gui.ALLOWED_PACKAGES:
            assert gui.package_label(package) == label
            assert gui.package_from_label(label) == package
            assert gui.package_from_label(package) == package

    def test_unknown_values(self):
        assert gui.package_label("custom/pkg") == "custom/pkg"
        assert gui.package_label(None) == ""
        assert gui.package_from_label("custom/pkg") is None
        assert gui.package_from_label("") is None
        assert gui.package_from_label(None) is None


class TestProbeBadge:
    def test_ok_prefers_recommended(self):
        report = make_report(
            {
                "chat_completions": probe(
                    "chat_completions", "503_no_channel", package=PACKAGE_OPENAI_COMPATIBLE
                ),
                "responses": probe(
                    "responses", "ok", ttft=123.4, package=PACKAGE_OPENAI_RESPONSES
                ),
            }
        )
        assert gui.format_probe_badge(report) == ("OK · 123 ms · openai/responses", "ok")

    def test_failures_list_distinct_status_labels(self):
        report = make_report(
            {
                "chat_completions": probe("chat_completions", "401_unauthorized_client"),
                "responses": probe("responses", "402_payment_required"),
            }
        )
        assert gui.format_probe_badge(report) == ("401 / 402", "error")

    def test_same_failure_collapses_and_short_statuses(self):
        report = make_report(
            {
                "chat_completions": probe("chat_completions", "empty_stream"),
                "responses": probe("responses", "empty_stream"),
            }
        )
        assert gui.format_probe_badge(report) == ("Empty Stream", "warn")

        report = make_report(
            {
                "chat_completions": probe("chat_completions", "503_no_channel"),
                "responses": probe("responses", "timeout"),
            }
        )
        assert gui.format_probe_badge(report) == ("503 / Timeout", "error")

    def test_empty_report(self):
        report = ModelProbeReport(provider_id="p", model_id="m", results={})
        assert gui.format_probe_badge(report) == ("Not probed", "muted")

    def test_status_label_fallbacks(self):
        assert gui.probe_status_label("ok") == "OK"
        assert gui.probe_status_label("402_payment_required") == "402"
        assert gui.probe_status_label("custom") == "custom"
        assert gui.probe_status_label(None) == "Error"


class TestMaskDiff:
    DIFF = (
        '@@ -1 +1 @@\n'
        '-  "model": "old"\n'
        '+  "model": "new"\n'
        '+        "apiKey": "sk-test-placeholder-9999"\n'
        '+        "baseURL": "https://api.example.com/v1"\n'
    )

    def test_masks_apikey_values_keeping_hint(self):
        masked = gui.mask_diff(self.DIFF)
        assert "sk-t...9999" in masked
        assert "sk-test-placeholder-9999" not in masked
        assert '"model": "new"' in masked
        assert "https://api.example.com/v1" in masked

    def test_masks_short_and_empty_apikey_as_stars(self):
        diff = '+ "apiKey": "short"\n+ "apiKey": ""\n'
        masked = gui.mask_diff(diff)
        assert '"apiKey": "***"' in masked
        assert "short" not in masked

    def test_masks_explicit_secrets_outside_apikey(self):
        diff = '+ "Authorization": "Bearer test-placeholder-header-token"\n'
        masked = gui.mask_diff(diff, ["test-placeholder-header-token", "", None, "abc"])
        assert "test...oken" in masked
        assert "test-placeholder-header-token" not in masked

    def test_empty_diff(self):
        assert gui.mask_diff("") == ""


class TestDetectOpencodeVersion:
    @pytest.mark.parametrize(
        ("stdout", "expected"),
        [
            ("opencode v2.5.1\n", "2.5.1"),
            ("opencode 1.18.21", "1.18.21"),
            ("v0.1.0-beta.2\n", "0.1.0-beta.2"),
            ("no version here", None),
            ("", None),
        ],
    )
    def test_parses_version(self, monkeypatch, stdout, expected):
        calls = []

        def fake_run(command, **kwargs):
            calls.append((command, kwargs))
            return SimpleNamespace(stdout=stdout, stderr="", returncode=0)

        monkeypatch.setattr(gui.subprocess, "run", fake_run)
        assert gui.detect_opencode_version() == expected
        assert calls[0][0] == ["opencode", "--version"]
        assert calls[0][1]["shell"] is False
        assert calls[0][1]["check"] is False

    def test_missing_binary_returns_none(self, monkeypatch):
        def fake_run(command, **kwargs):
            raise FileNotFoundError(2, "No such file", command[0])

        monkeypatch.setattr(gui.subprocess, "run", fake_run)
        assert gui.detect_opencode_version() is None

    def test_timeout_returns_none(self, monkeypatch):
        def fake_run(command, **kwargs):
            raise subprocess.TimeoutExpired(cmd=command, timeout=kwargs["timeout"])

        monkeypatch.setattr(gui.subprocess, "run", fake_run)
        assert gui.detect_opencode_version() is None


class TestBackups:
    def _target(self, tmp_path):
        target = tmp_path / "opencode.json"
        target.write_text('{"version": 1}\n')
        os.chmod(target, 0o644)
        return target

    def test_list_backups_newest_first_and_ignores_other_files(self, tmp_path):
        target = self._target(tmp_path)
        first = tmp_path / "opencode.json.bak-20260101-000001"
        second = tmp_path / "opencode.json.bak-20260102-000002"
        first.write_text("{}")
        second.write_text("{}")
        os.utime(first, (1000, 1000))
        os.utime(second, (2000, 2000))
        (tmp_path / "opencode.json.tmp").write_text("x")
        (tmp_path / "other.json.bak-1").write_text("x")
        (tmp_path / "opencode.json.bak-dir").mkdir()

        backups = gui.list_backups(target)
        assert [b.name for b in backups] == [second.name, first.name]
        assert backups[0].meta_text.endswith(backups[0].modified_text)
        assert len(gui.list_backups(target, limit=1)) == 1
        assert gui.list_backups(tmp_path / "missing" / "opencode.json") == []

    def test_restore_creates_safety_backup_and_writes_0600(self, tmp_path):
        target = self._target(tmp_path)
        backup = tmp_path / "opencode.json.bak-20260101-000001"
        backup.write_text('{"restored": true}\n')
        os.utime(backup, (1500, 1500))

        result = gui.restore_backup(target, backup)

        assert result.changed is True
        assert result.target == target
        assert result.restored_from == backup
        assert target.read_text() == '{"restored": true}\n'
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
        assert result.safety_backup is not None
        assert result.safety_backup.read_text() == '{"version": 1}\n'
        assert stat.S_IMODE(result.safety_backup.stat().st_mode) == 0o600
        names = [b.name for b in gui.list_backups(target)]
        assert names[0] == result.safety_backup.name

    def test_restore_when_target_missing_has_no_safety_backup(self, tmp_path):
        backup = tmp_path / "opencode.json.bak-20260101-000001"
        backup.write_text('{"fresh": true}\n')
        target = tmp_path / "opencode.json"
        result = gui.restore_backup(target, backup)
        assert result.changed is True
        assert result.safety_backup is None
        assert target.read_text() == '{"fresh": true}\n'
        assert stat.S_IMODE(target.stat().st_mode) == 0o600

    def test_restore_identical_is_noop(self, tmp_path):
        target = self._target(tmp_path)
        os.chmod(target, 0o600)
        backup = tmp_path / "opencode.json.bak-20260101-000001"
        backup.write_text('{"version": 1}\n')
        result = gui.restore_backup(target, backup)
        assert result.changed is False
        assert result.safety_backup is None
        # only the pre-existing backup is present; no new safety backup was made
        assert [b.name for b in gui.list_backups(target)] == [backup.name]

    def test_restore_rejects_invalid_json_and_missing_backup(self, tmp_path):
        target = self._target(tmp_path)
        bad = tmp_path / "opencode.json.bak-bad"
        bad.write_text("{not json")
        with pytest.raises(ConfigError, match="not valid JSON"):
            gui.restore_backup(target, bad)
        array = tmp_path / "opencode.json.bak-array"
        array.write_text("[1, 2]")
        with pytest.raises(ConfigError, match="JSON object"):
            gui.restore_backup(target, array)
        with pytest.raises(ConfigError, match="cannot read backup"):
            gui.restore_backup(target, tmp_path / "nope")
        # target untouched after failed restores
        assert target.read_text() == '{"version": 1}\n'
        assert json.loads(target.read_text()) == {"version": 1}


class TestCliAndImport:
    def test_import_does_not_import_tkinter(self):
        code = (
            "import sys; import opencode_profiles.gui; "
            "assert 'tkinter' not in sys.modules, 'tkinter imported eagerly'; "
            "print('ok')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
            cwd=str(gui.Path(__file__).resolve().parents[1]),
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "ok"

    def test_main_handles_missing_tk(self, monkeypatch, capsys):
        def fake_launch(**kwargs):
            raise gui.GuiUnavailableError("no tk here")

        monkeypatch.setattr(gui, "launch", fake_launch)
        assert gui.main([]) == 2
        captured = capsys.readouterr()
        assert "opencode-profiles: no tk here" in captured.err
        assert captured.out == ""

    def test_main_runs_launch_and_version(self, monkeypatch, capsys):
        called = []
        monkeypatch.setattr(gui, "launch", lambda **kwargs: called.append(kwargs))
        assert gui.main([]) == 0
        assert called == [{}]

        assert gui.main(["--version"]) == 0
        assert capsys.readouterr().out.strip() == "0.1.0"

    def test_launch_wraps_missing_tkinter(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "tkinter", None)
        with pytest.raises(gui.GuiUnavailableError, match="Tkinter is not available"):
            gui.launch()

    def test_python_m_entry_point_exists(self):
        proc = subprocess.run(
            [sys.executable, "-m", "opencode_profiles", "--version"],
            capture_output=True,
            text=True,
            check=False,
            cwd=str(gui.Path(__file__).resolve().parents[1]),
        )
        assert proc.returncode == 0
        assert proc.stdout.strip() == "0.1.0"
