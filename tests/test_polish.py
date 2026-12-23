"""Tests for final polish: legacy v1 migration, sanitized export/import,
corrupted-target restore and 10-backup rotation.

All tests are offline and use only ``tmp_path``.
"""

from __future__ import annotations

import copy
import json
import os
import stat

import pytest

from opencode_profiles import config_io, gui, storage
from opencode_profiles.config_io import (
    MAX_BACKUPS,
    ConfigError,
    ConfigReadError,
    ConfigValidationError,
    apply_plan,
    create_backup,
    detect_legacy_providers,
    format_config,
    migrate_legacy_providers,
    plan_apply,
    plan_legacy_migration,
    read_config,
    rotate_backups,
    validate_config,
)
from opencode_profiles.models import (
    PACKAGE_ANTHROPIC,
    PACKAGE_OPENAI_COMPATIBLE,
    PACKAGE_OPENAI_RESPONSES,
    ModelConfig,
    Profile,
    ProfileValidationError,
    ProviderConfig,
)
from opencode_profiles.storage import (
    API_KEY_PLACEHOLDER,
    ProfileStorageError,
    ProfileStore,
    export_sanitized_profile,
    exported_placeholder_providers,
    import_profile,
    import_profile_file,
    sanitize_profile,
    sanitize_profile_json,
)

LEGACY_SECRET = "sk-test-placeholder-123456"


def legacy_entry(
    *,
    npm: str | None = "@ai-sdk/openai-compatible",
    name: str = "Legacy AI",
    base_url: str = "https://legacy.test/v1",
    api_key: str = LEGACY_SECRET,
    models: dict | None = None,
    headers: dict | None = None,
) -> dict:
    entry: dict = {"name": name}
    if npm is not None:
        entry["npm"] = npm
    options: dict = {"baseURL": base_url, "apiKey": api_key}
    if headers is not None:
        options["headers"] = headers
    entry["options"] = options
    entry["models"] = models if models is not None else {
        "legacy/model-1": {"name": "Legacy Model 1"}
    }
    return entry


def legacy_config() -> dict:
    return {
        "$schema": config_io.SCHEMA_URL,
        "provider": {
            "legacyai": legacy_entry(),
        },
        "providers": {
            "other": {
                "name": "Other AI",
                "package": PACKAGE_OPENAI_RESPONSES,
                "settings": {"baseURL": "https://other.test/v1", "apiKey": "sk-test-placeholder-0008"},
                "headers": {"User-Agent": "opencode/2.5.1"},
                "models": {"m1": {"name": "Other M1", "limit": {"output": 8192}}},
            }
        },
        "model": "legacyai/legacy/model-1",
        "mcp": {"keep": {"type": "local"}},
        "permissions": {"edit": "ask"},
    }


def make_profile(name: str = "Work Setup") -> Profile:
    provider = ProviderConfig(
        name="Acme AI",
        package=PACKAGE_OPENAI_COMPATIBLE,
        base_url="https://api.acme.test/v1",
        api_key="sk-test-placeholder-9876",
        headers={
            "X-Title": "opencode-profiles",
            "Authorization": "Bearer sk-test-placeholder-9876",
        },
        models={"gpt-x": ModelConfig(name="Acme GPT-X", output_limit=4096)},
    )
    return Profile(
        name=name,
        description="Test profile",
        model="acme/gpt-x",
        providers={"acme": provider},
    )


# ---------------------------------------------------------------------------
# Legacy v1 provider detection & migration
# ---------------------------------------------------------------------------


class TestLegacyDetection:
    def test_detects_fixture_without_mutating_and_hides_key_from_repr(self):
        data = legacy_config()
        before = copy.deepcopy(data)

        found = detect_legacy_providers(data)

        assert data == before
        assert [p.provider_id for p in found] == ["legacyai"]
        provider = found[0]
        assert provider.migratable is True
        assert provider.issues == ()
        assert provider.npm == "@ai-sdk/openai-compatible"
        assert provider.package == PACKAGE_OPENAI_COMPATIBLE
        assert provider.name == "Legacy AI"
        assert provider.base_url == "https://legacy.test/v1"
        assert provider.api_key == LEGACY_SECRET
        assert list(provider.models) == ["legacy/model-1"]
        assert provider.models["legacy/model-1"] == ModelConfig(name="Legacy Model 1")
        assert LEGACY_SECRET not in repr(provider)

    def test_detects_anthropic_and_responses_packages(self):
        data = {
            "provider": {
                "anth": legacy_entry(npm="@ai-sdk/anthropic"),
                "oa": legacy_entry(npm="@ai-sdk/openai"),
                "resp": legacy_entry(npm="@ai-sdk/openai-responses"),
            }
        }
        found = {p.provider_id: p for p in detect_legacy_providers(data)}
        assert found["anth"].package == PACKAGE_ANTHROPIC
        assert found["oa"].package == PACKAGE_OPENAI_RESPONSES
        assert found["resp"].package == PACKAGE_OPENAI_RESPONSES
        assert all(p.migratable for p in found.values())

    def test_model_limits_are_preserved(self):
        data = {
            "provider": {
                "legacyai": legacy_entry(
                    models={
                        "m1": {"name": "Model One", "limit": {"output": 16384}},
                        "m2": {},
                        "m3": "Plain Name",
                    }
                )
            }
        }
        provider = detect_legacy_providers(data)[0]
        assert provider.models["m1"] == ModelConfig(name="Model One", output_limit=16384)
        assert provider.models["m2"] == ModelConfig(name="m2")
        assert provider.models["m3"] == ModelConfig(name="Plain Name")

    def test_problem_entries_are_flagged_not_migratable(self):
        data = {
            "provider": {
                "unknownpkg": legacy_entry(npm="@ai-sdk/google"),
                "missingurl": legacy_entry(base_url=""),
                "missingkey": legacy_entry(api_key=""),
                "nomodels": legacy_entry(models={}),
                "badentry": "not an object",
                "collision": legacy_entry(),
            },
            "providers": {
                "collision": {
                    "name": "Already v2",
                    "package": PACKAGE_OPENAI_COMPATIBLE,
                    "settings": {"baseURL": "https://v2.test/v1", "apiKey": "sk-test-placeholder-0009"},
                    "models": {"m": {"name": "M"}},
                }
            },
        }
        found = {p.provider_id: p for p in detect_legacy_providers(data)}
        assert found["unknownpkg"].migratable is False
        assert any("npm package" in issue for issue in found["unknownpkg"].issues)
        assert any("baseURL" in issue for issue in found["missingurl"].issues)
        assert any("apiKey" in issue for issue in found["missingkey"].issues)
        assert any("models" in issue for issue in found["nomodels"].issues)
        assert found["badentry"].migratable is False
        assert any("already defined" in issue for issue in found["collision"].issues)

        with pytest.raises(ConfigValidationError):
            migrate_legacy_providers(data, ["unknownpkg"])
        with pytest.raises(ConfigValidationError):
            migrate_legacy_providers(data, ["collision"])
        with pytest.raises(ConfigValidationError, match="not a legacy"):
            migrate_legacy_providers(data, ["nope"])

    def test_collision_with_different_v2_entry_is_flagged_but_already_migrated_is_not(self):
        data = legacy_config()
        conflict = copy.deepcopy(data)
        conflict["providers"]["legacyai"] = {
            "name": "Different v2",
            "package": PACKAGE_OPENAI_COMPATIBLE,
            "settings": {"baseURL": "https://other.test/v1", "apiKey": "sk-test-placeholder-0008"},
            "models": {"x": {"name": "X"}},
        }
        collided = detect_legacy_providers(conflict)[0]
        assert collided.migratable is False
        assert any("already defined" in issue for issue in collided.issues)

        migrated = migrate_legacy_providers(data, ["legacyai"])
        after = detect_legacy_providers(migrated)[0]
        assert after.already_migrated is True
        assert after.migratable is False
        assert after.issues == ()

    def test_non_object_or_empty_provider_section_yields_nothing(self):
        assert detect_legacy_providers(None) == []
        assert detect_legacy_providers({}) == []
        assert detect_legacy_providers({"provider": ["x"]}) == []
        assert detect_legacy_providers({"provider": {}}) == []


class TestLegacyMigration:
    def test_migrates_selected_entry_and_preserves_legacy_section(self):
        data = legacy_config()
        before = copy.deepcopy(data)

        migrated = migrate_legacy_providers(data, ["legacyai"])

        assert data == before
        # Nothing is deleted automatically.
        assert migrated["provider"] == data["provider"]
        assert migrated["providers"]["other"] == data["providers"]["other"]
        assert migrated["mcp"] == data["mcp"]
        assert migrated["permissions"] == data["permissions"]
        assert migrated["$schema"] == config_io.SCHEMA_URL

        v2 = migrated["providers"]["legacyai"]
        assert v2["name"] == "Legacy AI"
        assert v2["package"] == PACKAGE_OPENAI_COMPATIBLE
        assert v2["settings"] == {
            "baseURL": "https://legacy.test/v1",
            "apiKey": LEGACY_SECRET,
        }
        assert v2["models"] == {"legacy/model-1": {"name": "Legacy Model 1"}}
        assert "headers" not in v2
        assert validate_config(migrated) == []

    def test_headers_become_sibling_of_settings(self):
        data = {
            "$schema": config_io.SCHEMA_URL,
            "providers": {},
            "provider": {
                "legacyai": legacy_entry(
                    headers={"X-Title": "opencode-profiles", "HTTP-Referer": "https://x.test"}
                )
            },
        }
        migrated = migrate_legacy_providers(data, ["legacyai"])
        v2 = migrated["providers"]["legacyai"]
        assert v2["headers"] == {
            "X-Title": "opencode-profiles",
            "HTTP-Referer": "https://x.test",
        }
        assert "headers" not in v2["settings"]
        assert validate_config(migrated) == []
        assert "provider" in migrated

    def test_only_selected_entries_are_migrated_and_optional_removal(self):
        data = {
            "$schema": config_io.SCHEMA_URL,
            "providers": {},
            "provider": {
                "first": legacy_entry(name="First"),
                "second": legacy_entry(name="Second", npm="@ai-sdk/anthropic"),
            },
        }
        migrated = migrate_legacy_providers(data, ["second"])
        assert list(migrated["providers"]) == ["second"]
        assert set(migrated["provider"]) == {"first", "second"}

        removed = migrate_legacy_providers(data, ["second"], remove_from_legacy=True)
        assert list(removed["providers"]) == ["second"]
        assert list(removed["provider"]) == ["first"]
        assert validate_config(removed) == []

    def test_removing_all_legacy_entries_drops_provider_key(self):
        data = legacy_config()
        migrated = migrate_legacy_providers(data, ["legacyai"], remove_from_legacy=True)
        assert "provider" not in migrated
        # Root model ref still resolves through the new v2 provider.
        assert migrated["model"] == "legacyai/legacy/model-1"
        assert validate_config(migrated) == []

    def test_sets_root_model_when_missing(self):
        data = {
            "$schema": config_io.SCHEMA_URL,
            "providers": {},
            "provider": {
                "legacyai": legacy_entry(models={"m-1": {"name": "One"}}),
            },
        }
        migrated = migrate_legacy_providers(data, ["legacyai"])
        assert migrated["model"] == "legacyai/m-1"
        assert validate_config(migrated) == []

    def test_missing_schema_and_providers_are_added(self):
        data = {
            "provider": {"legacyai": legacy_entry()},
            "mcp": {"keep": True},
        }
        migrated = migrate_legacy_providers(data, ["legacyai"])
        assert migrated["$schema"] == config_io.SCHEMA_URL
        assert "legacyai" in migrated["providers"]
        assert migrated["mcp"] == {"keep": True}
        assert validate_config(migrated) == []

    def test_selected_ids_none_migrates_only_migratable_entries(self):
        data = {
            "$schema": config_io.SCHEMA_URL,
            "providers": {},
            "provider": {
                "good": legacy_entry(),
                "bad": legacy_entry(npm="@ai-sdk/google"),
            },
        }
        migrated = migrate_legacy_providers(data)
        assert list(migrated["providers"]) == ["good"]
        assert set(migrated["provider"]) == {"good", "bad"}

    def test_empty_selection_or_no_legacy_raises(self):
        with pytest.raises(ConfigValidationError):
            migrate_legacy_providers(legacy_config(), [])
        with pytest.raises(ConfigValidationError, match="no legacy"):
            migrate_legacy_providers({"providers": {}}, None)
        with pytest.raises(ConfigValidationError):
            migrate_legacy_providers([], None)  # type: ignore[arg-type]

    def test_plan_does_not_write_and_apply_creates_backup(self, tmp_path):
        target = tmp_path / "opencode.json"
        target.write_text(format_config(legacy_config()))
        before_text = target.read_text()

        plan = plan_legacy_migration(target, ["legacyai"])

        assert target.read_text() == before_text
        assert plan.has_changes is True
        assert plan.before == legacy_config()
        assert "legacyai" in plan.after["providers"]
        assert "provider" in plan.after
        assert LEGACY_SECRET in plan.diff  # raw plan is masked only by the GUI
        assert "+" in plan.diff

        result = apply_plan(plan)
        assert result.changed is True
        assert result.backup_path is not None
        assert result.backup_path.read_text() == before_text
        assert stat.S_IMODE(result.backup_path.stat().st_mode) == 0o600
        assert json.loads(target.read_text())["providers"]["legacyai"]["package"] == (
            PACKAGE_OPENAI_COMPATIBLE
        )

    def test_plan_missing_target_raises_config_read_error(self, tmp_path):
        with pytest.raises(ConfigReadError):
            plan_legacy_migration(tmp_path / "missing" / "opencode.json", ["legacyai"])

    def test_masked_migration_diff_does_not_leak_secret(self, tmp_path):
        target = tmp_path / "opencode.json"
        target.write_text(format_config(legacy_config()))
        plan = plan_legacy_migration(target, ["legacyai"])

        masked = gui.mask_diff(plan.diff, [LEGACY_SECRET])

        assert LEGACY_SECRET not in masked
        assert "sk-t...3456" in masked
        assert '"apiKey": "sk-t...3456"' in masked

    def test_masked_apply_diff_hides_keys_and_bearer_headers(self, tmp_path):
        target = tmp_path / "opencode.json"
        target.write_text(format_config({"$schema": config_io.SCHEMA_URL, "providers": {}}))
        profile = make_profile()
        plan = plan_apply(target, profile)

        secret = profile.providers["acme"].api_key
        masked = gui.mask_diff(plan.diff, [secret])

        assert secret not in masked
        assert "sk-t...9876" in masked
        assert "Bearer sk-t...9876" in masked
        # Non-secret headers remain visible.
        assert "opencode-profiles" in masked


# ---------------------------------------------------------------------------
# Sanitized export / import
# ---------------------------------------------------------------------------


class TestSanitizedExportImport:
    def test_sanitize_replaces_keys_and_masks_headers_without_mutating(self):
        profile = make_profile()
        original = copy.deepcopy(profile)

        payload = sanitize_profile(profile)
        provider = payload["providers"]["acme"]

        assert provider["settings"]["apiKey"] == API_KEY_PLACEHOLDER
        assert provider["headers"]["Authorization"] == f"Bearer {API_KEY_PLACEHOLDER}"
        assert provider["headers"]["X-Title"] == "opencode-profiles"
        assert profile == original
        assert "sk-test-placeholder-9876" not in json.dumps(payload)

    def test_sanitize_redacts_unrelated_sensitive_headers(self):
        profile = make_profile()
        profile.providers["acme"].headers["X-Api-Key"] = "test-placeholder-header-token"
        profile.providers["acme"].headers["Authorization"] = "Basic test-placeholder-basic"
        payload = sanitize_profile(profile)
        headers = payload["providers"]["acme"]["headers"]
        assert headers["X-Api-Key"] == API_KEY_PLACEHOLDER
        assert headers["Authorization"] == "Basic <API_KEY>"
        assert headers["X-Title"] == "opencode-profiles"
        text = json.dumps(payload)
        assert "test-placeholder-header-token" not in text
        assert "test-placeholder-basic" not in text

    def test_sanitized_json_and_export_file_are_secret_free_and_0600(self, tmp_path):
        profile = make_profile()
        text = sanitize_profile_json(profile)
        assert "sk-test-placeholder-9876" not in text
        assert json.loads(text)["providers"]["acme"]["settings"]["apiKey"] == API_KEY_PLACEHOLDER

        out = tmp_path / "export" / "work.json"
        written = export_sanitized_profile(profile, out)
        assert written == out
        assert "sk-test-placeholder-9876" not in out.read_text()
        assert stat.S_IMODE(out.stat().st_mode) == 0o600
        assert json.loads(out.read_text())["name"] == "Work Setup"

    def test_exported_placeholder_providers(self):
        payload = sanitize_profile(make_profile())
        assert exported_placeholder_providers(payload) == ["acme"]
        assert exported_placeholder_providers(json.dumps(payload)) == ["acme"]

        clean = copy.deepcopy(payload)
        clean["providers"]["acme"]["settings"]["apiKey"] = "sk-test-placeholder-0000"
        clean["providers"]["acme"]["headers"]["Authorization"] = "Bearer sk-test-placeholder-0000"
        assert exported_placeholder_providers(clean) == []

        no_key = copy.deepcopy(payload)
        no_key["providers"]["acme"]["settings"]["apiKey"] = ""
        assert exported_placeholder_providers(no_key) == ["acme"]
        assert exported_placeholder_providers("not json") == []
        assert exported_placeholder_providers({}) == []
        assert exported_placeholder_providers({"providers": []}) == []

    def test_import_restores_key_and_header_placeholder(self, tmp_path):
        profile = make_profile()
        exported = sanitize_profile_json(profile)

        with pytest.raises(ProfileStorageError, match="missing API key.*acme"):
            import_profile(exported)

        restored = import_profile(
            exported, api_keys={"acme": "sk-test-placeholder-123456789"}, name="Laptop Setup"
        )
        assert restored.name == "Laptop Setup"
        provider = restored.providers["acme"]
        assert provider.api_key == "sk-test-placeholder-123456789"
        assert provider.headers["Authorization"] == "Bearer sk-test-placeholder-123456789"
        assert provider.headers["X-Title"] == "opencode-profiles"
        assert provider.models["gpt-x"] == ModelConfig(name="Acme GPT-X", output_limit=4096)
        assert restored.validation_errors() == []

    def test_import_allow_placeholders_and_existing_key_header_fill(self):
        exported = sanitize_profile(make_profile())
        placeholder_profile = import_profile(exported, allow_placeholders=True)
        assert placeholder_profile.providers["acme"].api_key == API_KEY_PLACEHOLDER

        payload = copy.deepcopy(exported)
        payload["providers"]["acme"]["settings"]["apiKey"] = "sk-test-placeholder-0001"
        restored = import_profile(payload)
        assert restored.providers["acme"].api_key == "sk-test-placeholder-0001"
        assert restored.providers["acme"].headers["Authorization"] == "Bearer sk-test-placeholder-0001"

    def test_import_file_round_trip(self, tmp_path):
        profile = make_profile()
        out = export_sanitized_profile(profile, tmp_path / "work.json")
        restored = import_profile_file(out, api_keys={"acme": "sk-test-placeholder-5678"})
        assert restored.providers["acme"].api_key == "sk-test-placeholder-5678"
        assert restored.providers["acme"].base_url == profile.providers["acme"].base_url
        with pytest.raises(ProfileStorageError, match="cannot read"):
            import_profile_file(tmp_path / "missing.json")

    def test_import_rejects_invalid_payloads(self):
        with pytest.raises(ProfileStorageError, match="not valid JSON"):
            import_profile("{broken")
        with pytest.raises(ProfileStorageError, match="JSON object"):
            import_profile("[]")
        with pytest.raises(ProfileStorageError, match="invalid profile"):
            import_profile({"name": "x"})
        good = sanitize_profile(make_profile())
        bad = copy.deepcopy(good)
        bad["providers"]["acme"]["settings"]["headers"] = {"X": "y"}
        with pytest.raises(ProfileStorageError, match="invalid profile"):
            import_profile(bad, api_keys={"acme": "sk-test-placeholder-0010"})


# ---------------------------------------------------------------------------
# Backup rotation (last 10)
# ---------------------------------------------------------------------------


class TestBackupRotation:
    def test_config_io_keeps_last_ten_backups(self, tmp_path):
        target = tmp_path / "opencode.json"
        target.write_text('{"v": 0}\n')
        unrelated = tmp_path / "opencode.json.bak-manual"
        unrelated.write_text("keep me")
        other = tmp_path / "other.json.bak-20260101-000000"
        other.write_text("other")

        created = []
        for index in range(12):
            target.write_text(f'{{"v": {index}}}\n')
            backup = create_backup(target, timestamp=f"20260101-1200{index:02d}")
            assert backup is not None
            created.append(backup)

        remaining = sorted(
            p.name for p in tmp_path.iterdir() if p.name.startswith("opencode.json.bak-2026")
        )
        expected = [p.name for p in created[-MAX_BACKUPS:]]
        assert remaining == sorted(expected)
        assert MAX_BACKUPS == 10
        assert len(remaining) == 10
        assert created[0].name not in remaining
        assert created[1].name not in remaining
        assert created[-1].exists()
        assert created[-1].read_text() == '{"v": 11}\n'
        assert unrelated.exists() and other.exists()
        assert stat.S_IMODE(created[-1].stat().st_mode) == 0o600

    def test_config_io_rotation_orders_same_second_suffixes(self, tmp_path):
        target = tmp_path / "opencode.json"
        target.write_text('{"v": 0}\n')
        for index in range(13):
            target.write_text(f'{{"v": {index}}}\n')
            create_backup(target, timestamp="20260101-120000")

        remaining = sorted(
            (
                p
                for p in tmp_path.iterdir()
                if p.name.startswith("opencode.json.bak-")
            ),
            key=lambda p: int(p.name.rsplit("-", 1)[1]) if p.name.rsplit("-", 1)[1].isdigit() else 0,
        )
        assert len(remaining) == 10
        assert remaining[0].name == "opencode.json.bak-20260101-120000-3"
        assert remaining[-1].name == "opencode.json.bak-20260101-120000-12"
        # The newest backup holds the latest content and was not rotated away.
        assert remaining[-1].read_text() == '{"v": 12}\n'

    def test_rotate_backups_respects_custom_limit_and_ignores_unknown_files(self, tmp_path):
        target = tmp_path / "opencode.json"
        for ts in ("20260101-000001", "20260101-000002", "20260101-000003"):
            (tmp_path / f"opencode.json.bak-{ts}").write_text("{}")
        keep = tmp_path / "opencode.json.bak-keep"
        keep.write_text("{}")

        rotate_backups(target, tmp_path, limit=2)

        names = sorted(p.name for p in tmp_path.iterdir())
        assert names == [
            "opencode.json.bak-20260101-000002",
            "opencode.json.bak-20260101-000003",
            "opencode.json.bak-keep",
        ]
        rotate_backups(target, tmp_path / "missing", limit=0)

    def test_storage_save_keeps_last_ten_backups(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        store.save(make_profile())
        for index in range(12):
            snapshot = store.load("Work Setup")
            snapshot.providers["acme"].models["gpt-x"].name = f"Version {index}"
            store.save(snapshot, timestamp=f"20260101-1300{index:02d}")

        backups = store.backups_for("Work Setup")
        assert len(backups) == MAX_BACKUPS
        assert backups[-1].name == "work-setup.json.bak-20260101-130011"
        # A backup contains the content from before the save that created it.
        assert "Version 10" in backups[-1].read_text()
        assert store.load("Work Setup").providers["acme"].models["gpt-x"].name == "Version 11"

    def test_storage_delete_backups_are_rotated_too(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        store.save(make_profile())
        for index in range(12):
            store.save(make_profile(), timestamp=f"20260102-1400{index:02d}")
        # 12 save backups were rotated to 10.
        assert len(store.backups_for("Work Setup")) == MAX_BACKUPS
        store.delete("Work Setup", timestamp="20260103-000000")
        backups = store.backups_for("Work Setup")
        assert len(backups) == MAX_BACKUPS
        assert backups[-1].name == "work-setup.json.bak-20260103-000000"


# ---------------------------------------------------------------------------
# Corrupted target JSON & restore-latest-backup
# ---------------------------------------------------------------------------


class TestCorruptedTargetRecovery:
    def _corrupt_target(self, tmp_path):
        target = tmp_path / "opencode.json"
        target.write_text('{"providers": {"broken": ')
        older = tmp_path / "opencode.json.bak-20260101-000001"
        older.write_text('{"older": true}\n')
        os.utime(older, (1000, 1000))
        newer = tmp_path / "opencode.json.bak-20260102-000002"
        newer.write_text('{"newer": true}\n')
        os.utime(newer, (2000, 2000))
        return target, older, newer

    def test_read_config_reports_corrupted_json(self, tmp_path):
        target, _, _ = self._corrupt_target(tmp_path)
        with pytest.raises(ConfigReadError, match="not valid JSON"):
            read_config(target)
        with pytest.raises(ConfigError):
            plan_apply(target, make_profile())

    def test_latest_backup_and_restore_latest_backup(self, tmp_path):
        target, older, newer = self._corrupt_target(tmp_path)

        assert gui.latest_backup(target).path == newer
        assert gui.latest_backup(tmp_path / "missing" / "opencode.json") is None
        assert gui.restore_latest_backup(tmp_path / "missing" / "opencode.json") is None

        result = gui.restore_latest_backup(target)

        assert result is not None
        assert result.changed is True
        assert result.restored_from == newer
        assert target.read_text() == '{"newer": true}\n'
        assert read_config(target) == {"newer": True}
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
        # The corrupted file was backed up before being replaced.
        assert result.safety_backup is not None
        assert result.safety_backup.read_text() == '{"providers": {"broken": '
        assert older.exists()

    def test_list_backups_only_matches_target_prefix(self, tmp_path):
        target, older, newer = self._corrupt_target(tmp_path)
        (tmp_path / "opencode.json.tmp").write_text("x")
        (tmp_path / "other.json.bak-20260101-000000").write_text("x")
        (tmp_path / "opencode.json.bak-dir").mkdir()
        names = [b.name for b in gui.list_backups(target)]
        assert names == [newer.name, older.name]

    def test_safety_backup_rotation_on_repeated_restores(self, tmp_path):
        target = tmp_path / "opencode.json"
        target.write_text('{"v": 0}\n')
        for index in range(12):
            backup = tmp_path / f"opencode.json.bak-202501{index + 1:02d}-000000"
            backup.write_text(f'{{"restored": {index}}}\n')
            result = gui.restore_backup(target, backup)
            assert result.changed is True
            assert result.safety_backup is not None
            assert result.safety_backup.name.startswith("opencode.json.bak-")
        assert len(gui.list_backups(target)) <= 1 + MAX_BACKUPS
