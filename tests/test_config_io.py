"""Tests for opencode_profiles.config_io.

Every test operates on pytest's ``tmp_path``. The real
``~/.config/opencode/opencode.json`` is never read, written, or backed up.
"""

from __future__ import annotations

import copy
import json
import os
import re
import stat

import pytest

from opencode_profiles import config_io
from opencode_profiles.config_io import (
    PACKAGE_ANTHROPIC,
    PACKAGE_OPENAI_COMPATIBLE,
    PACKAGE_OPENAI_RESPONSES,
    SCHEMA_URL,
    ConfigError,
    ConfigReadError,
    ConfigValidationError,
    StalePlanError,
    apply_plan,
    apply_profile,
    atomic_write_json,
    config_path_for,
    create_backup,
    global_config_path,
    merge_profile,
    plan_apply,
    project_config_path,
    read_config,
    unified_diff,
    validate_config,
)
from opencode_profiles.models import (
    ModelConfig,
    Profile,
    ProfileValidationError,
    ProviderConfig,
    parse_model_ref,
    validate_profile_payload,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_provider(provider_id: str = "acme", *, model_id: str = "gpt-x", **overrides) -> ProviderConfig:
    fields = dict(
        name="Acme AI",
        package=PACKAGE_OPENAI_COMPATIBLE,
        base_url="https://api.acme.test/v1",
        api_key="sk-test-placeholder-0001",
        headers={"X-Title": "opencode-profiles"},
        models={model_id: ModelConfig(name="Acme GPT-X", output_limit=16384)},
    )
    fields.update(overrides)
    return ProviderConfig(**fields)


def make_profile(
    name: str = "Work",
    *,
    provider_id: str = "acme",
    model_id: str = "gpt-x",
    provider: ProviderConfig | None = None,
    description: str = "test profile",
) -> Profile:
    provider = provider if provider is not None else make_provider(provider_id, model_id=model_id)
    return Profile(
        name=name,
        description=description,
        model=f"{provider_id}/{model_id}",
        providers={provider_id: provider},
    )


def make_existing_config() -> dict:
    """A realistic config: schema, legacy ``provider``, v2 ``providers``, unrelated sections."""
    return {
        "$schema": SCHEMA_URL,
        "provider": {
            "legacyai": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Legacy AI",
                "options": {"baseURL": "https://legacy.test/v1", "apiKey": "sk-test-placeholder-0002"},
                "models": {"legacy/model-1": {"name": "Legacy Model 1"}},
            }
        },
        "providers": {
            "other": {
                "name": "Other AI",
                "package": PACKAGE_OPENAI_RESPONSES,
                "settings": {"baseURL": "https://other.test/v1", "apiKey": "sk-test-placeholder-0003"},
                "headers": {"User-Agent": "opencode/2.5.1"},
                "models": {"m1": {"name": "Other M1", "limit": {"output": 8192}}},
            }
        },
        "model": "legacyai/legacy/model-1",
        "mcp": {"servers": {"browse": {"type": "local", "command": ["/usr/local/bin/browse", "mcp"]}}},
        "permissions": {"edit": "ask"},
        "skills": {"paths": ["~/.config/opencode/skills"]},
    }


def valid_config() -> dict:
    return {
        "$schema": SCHEMA_URL,
        "providers": {
            "acme": {
                "name": "Acme AI",
                "package": PACKAGE_OPENAI_COMPATIBLE,
                "settings": {"baseURL": "https://api.acme.test/v1", "apiKey": "sk-test-placeholder-0004"},
                "headers": {"X-Title": "test"},
                "models": {"gpt-x": {"name": "GPT-X", "limit": {"output": 16384}}},
            }
        },
        "model": "acme/gpt-x",
    }


# ---------------------------------------------------------------------------
# Target paths
# ---------------------------------------------------------------------------


class TestPaths:
    def test_global_config_path_uses_given_home(self, tmp_path):
        expected = tmp_path / ".config" / "opencode" / "opencode.json"
        assert global_config_path(home=tmp_path) == expected
        assert config_path_for("global", home=tmp_path) == expected

    def test_global_path_follows_home_env_when_redirected(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        assert global_config_path() == tmp_path / ".config" / "opencode" / "opencode.json"

    def test_project_config_path(self, tmp_path):
        project = tmp_path / "repo"
        assert project_config_path(project) == project / "opencode.json"
        assert config_path_for("project", project_dir=project) == project / "opencode.json"

    def test_project_scope_requires_directory(self):
        with pytest.raises(ValueError, match="project_dir"):
            config_path_for("project")

    def test_unknown_scope_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="unknown scope"):
            config_path_for("weird", home=tmp_path)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------


def test_valid_configs_have_no_errors():
    assert validate_config(valid_config()) == []
    assert validate_config(make_existing_config()) == []


@pytest.mark.parametrize(
    ("mutate", "expected_fragment"),
    [
        (lambda c: c.update(providers=[]), "providers"),
        (lambda c: c.pop("providers"), "providers"),
        (lambda c: c.pop("$schema"), "$schema"),
        (lambda c: c.update({"$schema": "https://example.com/other.json"}), "$schema"),
        (lambda c: c.update(model="no-slash"), "model"),
        (lambda c: c.update(model="acme/"), "model"),
        (lambda c: c.update(model="ghost/gpt-x"), "unknown provider"),
        (lambda c: c.update(model="acme/missing"), "not defined for provider"),
        (lambda c: c.update(provider=[]), "legacy 'provider'"),
        (lambda c: c["providers"]["acme"].pop("name"), "providers.acme.name"),
        (lambda c: c["providers"]["acme"].pop("package"), "providers.acme.package"),
        (
            lambda c: c["providers"]["acme"].update(package="@ai-sdk/openai-compatible"),
            "providers.acme.package",
        ),
        (lambda c: c["providers"]["acme"].update(options={}), "unexpected key"),
        (lambda c: c["providers"]["acme"].update(npm="@ai-sdk/openai-compatible"), "unexpected key"),
        (lambda c: c["providers"]["acme"].pop("settings"), "providers.acme.settings"),
        (lambda c: c["providers"]["acme"]["settings"].pop("baseURL"), "settings.baseURL"),
        (lambda c: c["providers"]["acme"]["settings"].update(baseURL="ftp://x.test"), "baseURL"),
        (lambda c: c["providers"]["acme"]["settings"].pop("apiKey"), "settings.apiKey"),
        (lambda c: c["providers"]["acme"]["settings"].update(apiKey=""), "settings.apiKey"),
        (lambda c: c["providers"]["acme"]["settings"].update(apiKey=123), "settings.apiKey"),
        (lambda c: c["providers"]["acme"].update(headers=[]), "providers.acme.headers"),
        (lambda c: c["providers"]["acme"]["headers"].update({"X-Num": 5}), "headers.X-Num"),
        (lambda c: c["providers"]["acme"].pop("models"), "providers.acme.models"),
        (lambda c: c["providers"]["acme"].update(models={}), "at least one model"),
        (lambda c: c["providers"]["acme"]["models"]["gpt-x"].pop("name"), "models.gpt-x.name"),
        (
            lambda c: c["providers"]["acme"]["models"].update({"": {"name": "x"}}),
            "model IDs must be non-empty",
        ),
        (
            lambda c: c["providers"]["acme"]["models"]["gpt-x"].update({"id": "other"}),
            "unexpected key",
        ),
        (
            lambda c: c["providers"]["acme"]["models"]["gpt-x"].update(body={"max_tokens": 1}),
            "max_completion_tokens",
        ),
        (
            lambda c: c["providers"]["acme"]["models"]["gpt-x"].update(limit={"output": 0}),
            "limit.output",
        ),
        (
            lambda c: c["providers"]["acme"]["models"]["gpt-x"].update(limit={"output": -5}),
            "limit.output",
        ),
        (
            lambda c: c["providers"]["acme"]["models"]["gpt-x"].update(limit={"output": True}),
            "limit.output",
        ),
        (
            lambda c: c["providers"]["acme"]["models"]["gpt-x"].update(limit={"output": "16384"}),
            "limit.output",
        ),
        (
            lambda c: c["providers"]["acme"]["models"]["gpt-x"].update(limit={}),
            "limit.output",
        ),
        (
            lambda c: c["providers"]["acme"]["models"]["gpt-x"].update(limit={"input": 100}),
            "unexpected key",
        ),
    ],
)
def test_validate_config_rejects_schema_violations(mutate, expected_fragment):
    cfg = valid_config()
    mutate(cfg)
    errors = validate_config(cfg)
    assert errors, "expected validation errors"
    assert any(expected_fragment in e for e in errors), errors


def test_validate_config_rejects_non_object_root():
    assert validate_config([]) == ["config: root must be a JSON object"]


def test_headers_inside_settings_is_rejected_with_hint():
    cfg = valid_config()
    entry = cfg["providers"]["acme"]
    entry["settings"]["headers"] = entry.pop("headers")
    errors = validate_config(cfg)
    assert any("sibling" in e and "settings.headers" in e for e in errors), errors


def test_model_body_max_tokens_is_rejected_next_to_limit_output():
    cfg = valid_config()
    cfg["providers"]["acme"]["models"]["gpt-x"]["body"] = {"max_tokens": 16384}
    errors = validate_config(cfg)
    assert any("body" in e and "max_completion_tokens" in e for e in errors), errors


def test_validate_config_accepts_legacy_provider_model_reference():
    cfg = make_existing_config()
    # Model IDs with slashes resolve against the legacy provider's own models.
    assert cfg["model"] == "legacyai/legacy/model-1"
    assert validate_config(cfg) == []


def test_validate_config_flags_missing_legacy_model():
    cfg = make_existing_config()
    cfg["model"] = "legacyai/not-there"
    errors = validate_config(cfg)
    assert any("legacy provider" in e for e in errors), errors


def test_profile_round_trip_and_raw_payload_validation():
    profile = make_profile()
    payload = profile.to_dict()
    assert payload["version"] == 1
    assert Profile.from_dict(payload) == profile

    bad = copy.deepcopy(payload)
    entry = bad["providers"]["acme"]
    entry["settings"]["headers"] = entry.pop("headers")
    errors = validate_profile_payload(bad)
    assert any("sibling" in e for e in errors), errors
    with pytest.raises(ProfileValidationError):
        Profile.from_dict(bad)


# ---------------------------------------------------------------------------
# Merge rules
# ---------------------------------------------------------------------------


class TestMerge:
    def test_writes_strict_v2_provider_shape(self):
        existing = make_existing_config()
        snapshot = copy.deepcopy(existing)
        merged = merge_profile(existing, make_profile())

        assert existing == snapshot, "merge_profile must not mutate its input"
        assert merged["$schema"] == SCHEMA_URL
        assert merged["model"] == "acme/gpt-x"
        assert merged["providers"]["acme"] == {
            "name": "Acme AI",
            "package": PACKAGE_OPENAI_COMPATIBLE,
            "settings": {"baseURL": "https://api.acme.test/v1", "apiKey": "sk-test-placeholder-0001"},
            "headers": {"X-Title": "opencode-profiles"},
            "models": {"gpt-x": {"name": "Acme GPT-X", "limit": {"output": 16384}}},
        }
        entry = merged["providers"]["acme"]
        assert "headers" in entry
        assert "headers" not in entry["settings"]
        assert "options" not in entry and "npm" not in entry
        assert validate_config(merged) == []

    def test_preserves_unrelated_keys_providers_and_legacy_entries(self):
        existing = make_existing_config()
        snapshot = copy.deepcopy(existing)
        merged = merge_profile(existing, make_profile())

        assert merged["providers"]["other"] == snapshot["providers"]["other"]
        assert merged["provider"] == snapshot["provider"]
        for key in ("mcp", "permissions", "skills"):
            assert merged[key] == snapshot[key]
        assert set(merged) == set(snapshot) | {"providers"}
        assert set(merged["providers"]) == {"other", "acme"}

    def test_never_generates_body_max_tokens(self):
        merged = merge_profile({}, make_profile())
        model_entry = merged["providers"]["acme"]["models"]["gpt-x"]
        assert model_entry == {"name": "Acme GPT-X", "limit": {"output": 16384}}
        assert "body" not in model_entry
        text = config_io.format_config(merged)
        assert "max_tokens" not in text
        assert "body" not in merged["providers"]["acme"]

    def test_provider_without_headers_omits_headers_key(self):
        profile = make_profile(provider=make_provider(headers={}))
        merged = merge_profile({}, profile)
        assert "headers" not in merged["providers"]["acme"]

    def test_model_without_output_limit_has_no_limit_key(self):
        profile = make_profile(provider=make_provider(models={"gpt-x": ModelConfig(name="Acme GPT-X")}))
        merged = merge_profile({}, profile)
        assert merged["providers"]["acme"]["models"]["gpt-x"] == {"name": "Acme GPT-X"}

    @pytest.mark.parametrize(
        "package", [PACKAGE_OPENAI_COMPATIBLE, PACKAGE_OPENAI_RESPONSES, PACKAGE_ANTHROPIC]
    )
    def test_all_three_packages_are_accepted(self, package):
        profile = make_profile(provider=make_provider(package=package))
        merged = merge_profile({}, profile)
        assert merged["providers"]["acme"]["package"] == package
        assert validate_config(merged) == []

    def test_unknown_package_is_rejected(self):
        profile = make_profile(provider=make_provider(package="@ai-sdk/openai-compatible"))
        with pytest.raises(ConfigValidationError) as excinfo:
            merge_profile({}, profile)
        assert any("package" in e for e in excinfo.value.errors)

    def test_model_ids_with_slashes_are_preserved(self):
        model_id = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
        profile = make_profile(provider_id="river", model_id=model_id)
        merged = merge_profile({}, profile)

        assert merged["model"] == f"river/{model_id}"
        assert parse_model_ref(merged["model"]) == ("river", model_id)
        assert merged["providers"]["river"]["models"][model_id] == {
            "name": "Acme GPT-X",
            "limit": {"output": 16384},
        }
        assert validate_config(merged) == []

    def test_merges_into_legacy_only_config_without_schema(self):
        existing = {
            "provider": {
                "fireworks": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Fireworks AI",
                    "options": {"baseURL": "https://api.fireworks.test/v1", "apiKey": "sk-test-placeholder-0005"},
                    "models": {"accounts/fireworks/models/m": {"name": "M"}},
                }
            },
            "model": "fireworks/accounts/fireworks/models/m",
            "mcp": {"servers": {}},
        }
        snapshot = copy.deepcopy(existing)

        merged = merge_profile(existing, make_profile(), activate=False)
        assert merged["$schema"] == SCHEMA_URL
        assert merged["provider"] == snapshot["provider"]
        assert merged["mcp"] == snapshot["mcp"]
        assert merged["model"] == snapshot["model"]  # selection untouched
        assert merged["providers"]["acme"]["name"] == "Acme AI"
        assert validate_config(merged) == []

    def test_activate_false_keeps_existing_valid_model_but_adds_provider(self):
        merged = merge_profile(make_existing_config(), make_profile(), activate=False)
        assert merged["model"] == "legacyai/legacy/model-1"
        assert "acme" in merged["providers"]
        assert validate_config(merged) == []

    def test_activate_true_replaces_existing_model_selection(self):
        merged = merge_profile(make_existing_config(), make_profile(), activate=True)
        assert merged["model"] == "acme/gpt-x"

    def test_activate_true_is_the_default(self):
        merged = merge_profile(make_existing_config(), make_profile())
        assert merged["model"] == "acme/gpt-x"

    def test_activate_false_without_existing_model_uses_profile_model(self):
        merged = merge_profile({"mcp": {"servers": {}}}, make_profile(), activate=False)
        assert merged["model"] == "acme/gpt-x"
        assert validate_config(merged) == []

    def test_activate_false_keeps_model_selection_even_if_provider_is_replaced(self):
        existing = make_existing_config()
        existing["providers"]["acme"] = {
            "name": "Acme v1",
            "package": PACKAGE_OPENAI_COMPATIBLE,
            "settings": {"baseURL": "https://old.acme.test/v1", "apiKey": "sk-test-placeholder-0006"},
            "models": {"old-model": {"name": "Old Model"}},
        }
        existing["model"] = "acme/old-model"
        with pytest.raises(ConfigValidationError, match="not defined for provider"):
            merge_profile(existing, make_profile(), activate=False)

    def test_replaces_only_same_provider_id(self):
        existing = make_existing_config()
        existing["providers"]["acme"] = {
            "name": "Old Acme",
            "package": PACKAGE_OPENAI_RESPONSES,
            "settings": {"baseURL": "https://old.acme.test/v1", "apiKey": "sk-test-placeholder-0006"},
            "models": {"old": {"name": "Old"}},
        }
        merged = merge_profile(existing, make_profile())
        assert merged["providers"]["acme"]["name"] == "Acme AI"
        assert "old" not in merged["providers"]["acme"]["models"]
        assert merged["providers"]["other"] == existing["providers"]["other"]
        assert merged["provider"] == existing["provider"]

    def test_rejects_non_object_existing(self):
        with pytest.raises(ConfigValidationError):
            merge_profile(["not", "a", "dict"], make_profile())  # type: ignore[arg-type]

    def test_rejects_existing_providers_that_is_not_an_object(self):
        with pytest.raises(ConfigValidationError) as excinfo:
            merge_profile({"providers": "nope"}, make_profile())
        assert any("providers" in e for e in excinfo.value.errors)

    def test_refuses_to_merge_when_existing_v2_provider_is_invalid(self):
        existing = make_existing_config()
        existing["providers"]["broken"] = {
            "name": "Broken",
            "npm": "@ai-sdk/openai-compatible",
            "options": {"baseURL": "https://broken.test/v1", "apiKey": "sk-test-placeholder-0007"},
            "models": {"m": {"name": "M"}},
        }
        with pytest.raises(ConfigValidationError) as excinfo:
            merge_profile(existing, make_profile())
        assert any("providers.broken" in e for e in excinfo.value.errors)

    def test_rejects_profile_with_dangling_model_reference(self):
        profile = Profile(name="Bad", model="acme/does-not-exist", providers={"acme": make_provider()})
        with pytest.raises(ConfigValidationError) as excinfo:
            merge_profile({}, profile)
        assert any("does-not-exist" in e for e in excinfo.value.errors)

    def test_rejects_profile_with_empty_providers(self):
        profile = Profile(name="Empty", model="acme/gpt-x", providers={})
        with pytest.raises(ConfigValidationError) as excinfo:
            merge_profile({}, profile)
        assert any("at least one provider" in e for e in excinfo.value.errors)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


class TestReadConfig:
    def test_missing_file_returns_empty_dict(self, tmp_path):
        assert read_config(tmp_path / "opencode.json") == {}

    def test_missing_file_with_missing_ok_false(self, tmp_path):
        with pytest.raises(ConfigReadError, match="not found"):
            read_config(tmp_path / "opencode.json", missing_ok=False)

    def test_invalid_json_raises(self, tmp_path):
        path = tmp_path / "opencode.json"
        path.write_text('{"model": ', encoding="utf-8")
        with pytest.raises(ConfigReadError, match="not valid JSON"):
            read_config(path)

    def test_non_object_root_raises(self, tmp_path):
        path = tmp_path / "opencode.json"
        path.write_text("[1, 2, 3]", encoding="utf-8")
        with pytest.raises(ConfigReadError, match="JSON object"):
            read_config(path)

    def test_reads_valid_config(self, tmp_path):
        path = tmp_path / "opencode.json"
        cfg = make_existing_config()
        path.write_text(json.dumps(cfg), encoding="utf-8")
        assert read_config(path) == cfg


# ---------------------------------------------------------------------------
# Diff preview
# ---------------------------------------------------------------------------


def test_unified_diff_is_empty_when_identical():
    assert unified_diff('{\n  "a": 1\n}\n', '{\n  "a": 1\n}\n') == ""


def test_unified_diff_renders_new_file_against_dev_null():
    diff = unified_diff("", '{\n  "a": 1\n}\n', filename="opencode.json")
    assert diff.startswith("--- /dev/null\n+++ b/opencode.json\n@@")
    assert '+  "a": 1' in diff


# ---------------------------------------------------------------------------
# Plan / apply
# ---------------------------------------------------------------------------


class TestPlanApply:
    def test_plan_for_new_file_is_preview_only(self, tmp_path):
        target = tmp_path / "project" / "opencode.json"
        plan = plan_apply(target, make_profile())

        assert not target.exists()
        assert not target.parent.exists()
        assert plan.existed is False
        assert plan.before is None
        assert plan.has_changes is True
        assert plan.target == target
        assert plan.diff.startswith("--- /dev/null\n+++ b/opencode.json\n@@")
        assert '+  "$schema": "https://opencode.ai/config.json",' in plan.diff
        assert '+    "acme": {' in plan.diff
        assert list(tmp_path.iterdir()) == []

    def test_plan_for_existing_file_is_preview_only(self, tmp_path):
        target = tmp_path / "opencode.json"
        existing = make_existing_config()
        atomic_write_json(target, existing)
        original_bytes = target.read_bytes()

        plan = plan_apply(target, make_profile())

        assert plan.existed is True
        assert plan.before == existing
        assert target.read_bytes() == original_bytes
        assert sorted(p.name for p in tmp_path.iterdir()) == ["opencode.json"]
        assert plan.diff.startswith("--- a/opencode.json\n+++ b/opencode.json\n@@")
        assert '-  "model": "legacyai/legacy/model-1",' in plan.diff
        assert '+  "model": "acme/gpt-x",' in plan.diff
        assert plan.has_changes is True
        assert plan.after["model"] == "acme/gpt-x"
        assert plan.after["providers"]["other"] == existing["providers"]["other"]

    def test_apply_plan_creates_new_file_with_0600(self, tmp_path):
        target = tmp_path / "nested" / "project" / "opencode.json"
        plan = plan_apply(target, make_profile())

        result = apply_plan(plan)

        assert result.changed is True
        assert result.backup_path is None
        assert result.target == target
        assert result.diff == plan.diff
        on_disk = read_config(target)
        assert on_disk == plan.after
        assert validate_config(on_disk) == []
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
        assert [p.name for p in target.parent.iterdir()] == ["opencode.json"]

    def test_apply_existing_creates_backup_and_writes_0600(self, tmp_path):
        target = tmp_path / "opencode.json"
        existing = make_existing_config()
        target.write_text(json.dumps(existing) + "\n", encoding="utf-8")
        os.chmod(target, 0o644)
        original_bytes = target.read_bytes()

        plan = plan_apply(target, make_profile())
        result = apply_plan(plan)

        assert result.changed is True
        assert result.backup_path is not None
        backup = result.backup_path
        assert backup.parent == tmp_path
        assert re.fullmatch(r"opencode\.json\.bak-\d{8}-\d{6}", backup.name), backup.name
        assert backup.read_bytes() == original_bytes
        assert stat.S_IMODE(backup.stat().st_mode) == 0o600

        assert target.read_bytes() != original_bytes
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
        on_disk = read_config(target)
        assert on_disk == plan.after
        assert validate_config(on_disk) == []
        assert on_disk["provider"] == existing["provider"]
        assert on_disk["mcp"] == existing["mcp"]
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["opencode.json", backup.name])

    def test_apply_plan_without_changes_does_not_write_or_back_up(self, tmp_path):
        target = tmp_path / "opencode.json"
        assert apply_profile(target, make_profile()).changed is True
        entries_before = sorted(p.name for p in tmp_path.iterdir())
        inode_before = target.stat().st_ino
        mtime_before = target.stat().st_mtime_ns

        plan = plan_apply(target, make_profile())
        assert plan.has_changes is False
        assert plan.diff == ""
        result = apply_plan(plan)

        assert result.changed is False
        assert result.backup_path is None
        assert sorted(p.name for p in tmp_path.iterdir()) == entries_before
        assert target.stat().st_ino == inode_before
        assert target.stat().st_mtime_ns == mtime_before

    def test_repeated_apply_creates_distinct_timestamped_backups(self, tmp_path):
        target = tmp_path / "opencode.json"
        profile_a = make_profile("A")
        profile_b = make_profile("B", provider_id="beta", model_id="m2")

        first = apply_profile(target, profile_a)
        assert first.changed is True and first.backup_path is None
        content_a = target.read_bytes()

        second = apply_profile(target, profile_b)
        assert second.backup_path is not None
        assert second.backup_path.read_bytes() == content_a
        content_b = target.read_bytes()

        third = apply_profile(target, profile_a)
        assert third.backup_path is not None
        assert third.backup_path.read_bytes() == content_b

        backups = sorted(p for p in tmp_path.iterdir() if ".bak-" in p.name)
        assert len(backups) == 2  # first apply created no backup
        assert len({p.name for p in backups}) == 2
        assert content_a != content_b

    def test_stale_plan_is_rejected(self, tmp_path):
        target = tmp_path / "opencode.json"
        atomic_write_json(target, make_existing_config())
        plan = plan_apply(target, make_profile())

        externally_modified = make_existing_config()
        externally_modified["mcp"] = {"servers": {"changed": True}}
        atomic_write_json(target, externally_modified)
        before = target.read_bytes()

        with pytest.raises(StalePlanError):
            apply_plan(plan)

        assert target.read_bytes() == before
        assert sorted(p.name for p in tmp_path.iterdir()) == ["opencode.json"]

    def test_plan_for_missing_file_is_stale_if_file_appears(self, tmp_path):
        target = tmp_path / "opencode.json"
        plan = plan_apply(target, make_profile())
        atomic_write_json(target, make_existing_config())
        before = target.read_bytes()

        with pytest.raises(StalePlanError):
            apply_plan(plan)

        assert target.read_bytes() == before

    def test_plan_rejects_invalid_existing_json(self, tmp_path):
        target = tmp_path / "opencode.json"
        target.write_text("{not json", encoding="utf-8")
        with pytest.raises(ConfigReadError):
            plan_apply(target, make_profile())
        assert target.read_text(encoding="utf-8") == "{not json"

    def test_plan_refuses_to_merge_into_schema_invalid_existing_config(self, tmp_path):
        target = tmp_path / "opencode.json"
        bad = make_existing_config()
        other = bad["providers"]["other"]
        other["settings"]["headers"] = other.pop("headers")
        target.write_text(json.dumps(bad), encoding="utf-8")

        with pytest.raises(ConfigValidationError):
            plan_apply(target, make_profile())

        assert read_config(target) == bad
        assert sorted(p.name for p in tmp_path.iterdir()) == ["opencode.json"]


# ---------------------------------------------------------------------------
# Backups and low-level atomic writes
# ---------------------------------------------------------------------------


def test_create_backup_returns_none_for_missing_file(tmp_path):
    assert create_backup(tmp_path / "missing.json") is None
    assert list(tmp_path.iterdir()) == []


def test_create_backup_collision_appends_counter(tmp_path):
    target = tmp_path / "opencode.json"
    target.write_text('{"a": 1}\n', encoding="utf-8")

    first = create_backup(target, timestamp="20260101-120000")
    second = create_backup(target, timestamp="20260101-120000")
    third = create_backup(target, timestamp="20260101-120000")

    assert first.name == "opencode.json.bak-20260101-120000"
    assert second.name == "opencode.json.bak-20260101-120000-1"
    assert third.name == "opencode.json.bak-20260101-120000-2"
    for backup in (first, second, third):
        assert backup.read_text(encoding="utf-8") == '{"a": 1}\n'
        assert stat.S_IMODE(backup.stat().st_mode) == 0o600
    assert target.read_text(encoding="utf-8") == '{"a": 1}\n'


def test_failed_atomic_write_keeps_original_and_cleans_temp_files(tmp_path, monkeypatch):
    target = tmp_path / "opencode.json"
    atomic_write_json(target, make_existing_config())
    original = target.read_bytes()
    plan = plan_apply(target, make_profile())

    def boom(src, dst):
        raise OSError("simulated rename failure")

    monkeypatch.setattr(config_io.os, "replace", boom)
    with pytest.raises(ConfigError, match="failed to write"):
        apply_plan(plan)
    monkeypatch.undo()

    assert target.read_bytes() == original
    names = sorted(p.name for p in tmp_path.iterdir())
    # The backup made before the failed write stays; no temp files remain.
    assert len(names) == 2
    assert any(name.startswith("opencode.json.bak-") for name in names)
    assert not any(name.endswith(".tmp") for name in names)
